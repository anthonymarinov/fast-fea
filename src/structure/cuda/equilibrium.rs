//! Per-record residual operator. A record owns its damping, and one worker
//! stream orders trial evaluation, residual assembly and the correction solve.
use super::{budget, Device, Lu};
use crate::structure::{
    history::{Balance, Iterate, Precision, LARGE_FRAME},
    linear::Forces,
    Model,
};
use anyhow::{ensure, Result};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, LaunchConfig, PushKernelArg};
use mechanics::structure::{SpringState, SpringTrial};
use std::sync::Arc;

// A nonlinear hinge uses more registers than a purely elastic term.
// Keep blocks small enough for the most expensive trial branch.
fn grid(n: u32) -> LaunchConfig {
    LaunchConfig {
        block_dim: (128, 1, 1),
        grid_dim: (n.div_ceil(128), 1, 1),
        shared_mem_bytes: 0,
    }
}

struct Size {
    entries: usize,
    terms: usize,
    kinematics: usize,
    springs: usize,
    n: usize,
}

impl Size {
    fn new(model: &Model) -> Self {
        let mut entries = model.system.k.len();
        let mut kinematics = 0;
        let mut terms = 0;
        for (axial, row, _) in model.effects.terms() {
            entries += row.len();
            kinematics += axial.len() + row.len();
            terms += 1;
        }
        Self {
            entries,
            terms,
            kinematics,
            springs: model.effects.springs.len(),
            n: model.system.graph.ncols(),
        }
    }

    fn immutable(&self) -> usize {
        4 * (self.n + 1)
            + 28 * self.entries
            + 4 * (2 * self.terms + 1)
            + 12 * self.kinematics.max(1)
            + 24 * self.terms.max(1)
            + 24 * self.springs.max(1)
    }

    fn lanes(&self) -> usize {
        self.n.div_ceil(64)
    }

    fn bytes(&self) -> usize {
        self.immutable()
            + 24 * self.lanes()
            + 80 * self.n
            + 8 * self.terms.max(1)
            + 72 * self.springs.max(1)
    }
}

pub(super) fn storage(model: &Model) -> usize {
    if model.system.graph.ncols() > LARGE_FRAME {
        Size::new(model).bytes()
    } else {
        0
    }
}

pub(super) struct Equilibrium {
    pub(super) bytes: usize,
    balance: CudaFunction,
    reduce: CudaFunction,
    maxima: CudaSlice<[f64; 3]>,
    increment: CudaFunction,
    trials: CudaFunction,
    rows: CudaSlice<u32>,
    col: CudaSlice<u32>,
    weights: CudaSlice<[f64; 3]>,
    ptr: CudaSlice<u32>,
    ids: CudaSlice<u32>,
    coeff: CudaSlice<f64>,
    laws: CudaSlice<[f64; 3]>,
    deterioration: CudaSlice<[f64; 3]>,
    prev: CudaSlice<[f64; 3]>,
    trial: CudaSlice<[f64; 6]>,
    forces: CudaSlice<f64>,
    q: CudaSlice<f64>,
    v: CudaSlice<f64>,
    a: CudaSlice<f64>,
    tail: CudaSlice<[f64; 2]>,
    load: CudaSlice<f64>,
    internal: CudaSlice<f64>,
    viscous: CudaSlice<f64>,
    out: CudaSlice<f64>,
}

impl Equilibrium {
    fn new(
        device: &mut Device,
        module: &Arc<CudaModule>,
        model: &Model,
        f: &Forces,
    ) -> Result<Self> {
        let size = Size::new(model);
        let n = size.n;
        ensure!(
            size.entries <= u32::MAX as usize
                && size.kinematics <= u32::MAX as usize
                && n + size.terms <= u32::MAX as usize,
            "CUDA equilibrium graph exceeds 32-bit indices"
        );
        let s = device.handle.stream();
        budget(size.bytes(), s.context().mem_get_info()?.0)?;
        let system = &model.system;
        let mut rows = vec![0u32; n + 1];
        for &i in system.graph.row_idx() {
            rows[i + 1] += 1;
        }
        for (_, row, _) in model.effects.terms() {
            for &(i, _) in row {
                rows[i + 1] += 1;
            }
        }
        for i in 0..n {
            rows[i + 1] += rows[i];
        }
        let mut next = rows.clone();
        let mut col = vec![0u32; size.entries];
        let mut weights = vec![[0.; 3]; size.entries];
        let mut insert = |i: usize, j: usize, w| {
            let p = next[i] as usize;
            next[i] += 1;
            col[p] = j as u32;
            weights[p] = w;
        };
        for j in 0..n {
            for p in system.graph.col_range(j) {
                insert(
                    system.graph.row_idx()[p],
                    j,
                    [system.k[p], f.damping[p], system.m[p]],
                );
            }
        }
        // The second part of each equation references the force array.
        // Preserve model order even when many chords share a master DOF.
        let mut ptr = vec![0u32];
        let mut ids = vec![0u32; size.kinematics.max(1)];
        let mut coeff = vec![0.; size.kinematics.max(1)];
        let mut laws = vec![[0.; 3]; size.terms.max(1)];
        let mut at = 0;
        for (t, (axial, row, law)) in model.effects.terms().enumerate() {
            laws[t] = law;
            for part in [axial, row] {
                for &(i, w) in part {
                    ids[at] = i as u32;
                    coeff[at] = w;
                    at += 1;
                }
                ptr.push(at as u32);
            }
            for &(i, w) in row {
                insert(i, n + t, [w, 0., 0.]);
            }
        }
        let mut deterioration = vec![[0.; 3]; size.springs.max(1)];
        for (row, spring) in deterioration.iter_mut().zip(&model.effects.springs) {
            if let Some(d) = spring.deterioration {
                *row = [d.onset_rad, d.capacity_rad, d.residual_fraction];
            }
        }
        let bytes = size.bytes();
        let op = Self {
            bytes,
            reduce: module.load_function("frame_maxima")?,
            maxima: s.alloc_zeros(size.lanes())?,
            balance: module.load_function("frame_balance")?,
            increment: module.load_function("frame_increment")?,
            trials: module.load_function("frame_trials")?,
            rows: s.clone_htod(&rows)?,
            col: s.clone_htod(&col)?,
            weights: s.clone_htod(&weights)?,
            ptr: s.clone_htod(&ptr)?,
            ids: s.clone_htod(&ids)?,
            coeff: s.clone_htod(&coeff)?,
            laws: s.clone_htod(&laws)?,
            deterioration: s.clone_htod(&deterioration)?,
            prev: s.alloc_zeros(size.springs.max(1))?,
            trial: s.alloc_zeros(size.springs.max(1))?,
            forces: s.alloc_zeros(size.terms.max(1))?,
            q: s.alloc_zeros(n)?,
            v: s.alloc_zeros(n)?,
            a: s.alloc_zeros(n)?,
            tail: s.alloc_zeros(n)?,
            load: s.alloc_zeros(n)?,
            internal: s.alloc_zeros(n)?,
            viscous: s.alloc_zeros(n)?,
            out: s.alloc_zeros(2 * n)?,
        };
        device.stats.allocated_bytes += bytes;
        device.stats.host_to_device_bytes += size.immutable() as u64;
        Ok(op)
    }

    fn evaluate(
        &mut self,
        device: &mut Device,
        model: &Model,
        x: &Iterate,
        first: bool,
    ) -> Result<Balance> {
        let s = device.handle.stream();
        let n = self.q.len() as u32;
        let count = (self.ptr.len() / 2) as u32;
        let hinges = &model.effects.springs;
        let chords = count - hinges.len() as u32;
        let mode = match x.precision {
            Precision::Ordinary => 0u32,
            Precision::Compensated => 1,
            Precision::Refined => 2,
        };
        let stats = &mut device.stats;
        if first {
            ensure!(
                mode == 0 && x.prev.len() == hinges.len(),
                "invalid CUDA predictor"
            );
            s.memcpy_htod(x.q, &mut self.q)?;
            s.memcpy_htod(x.v, &mut self.v)?;
            s.memcpy_htod(x.a, &mut self.a)?;
            s.memcpy_htod(x.load, &mut self.load)?;
            stats.host_to_device_bytes += 32 * u64::from(n);
            if !hinges.is_empty() {
                let prev: Vec<_> = x
                    .prev
                    .iter()
                    .map(|p| [p.state.plastic, p.state.dissipated, p.state.cumulative])
                    .collect();
                s.memcpy_htod(&prev, &mut self.prev)?;
                stats.host_to_device_bytes += 24 * hinges.len() as u64;
            }
        }
        // Both kernels use the bounded row pointers packed above. State is
        // read-only until all rows pass and the host accepts this attempt.
        unsafe {
            if count > 0 {
                s.launch_builder(&self.trials)
                    .arg(&count)
                    .arg(&chords)
                    .arg(&self.ptr)
                    .arg(&self.ids)
                    .arg(&self.coeff)
                    .arg(&self.laws)
                    .arg(&self.q)
                    .arg(&self.deterioration)
                    .arg(&self.prev)
                    .arg(&mut self.forces)
                    .arg(&mut self.trial)
                    .launch(grid(count))?;
            }
            s.launch_builder(&self.balance)
                .arg(&n)
                .arg(&mode)
                .arg(&x.rtol)
                .arg(&self.rows)
                .arg(&self.col)
                .arg(&self.weights)
                .arg(&self.q)
                .arg(&self.v)
                .arg(&self.a)
                .arg(&self.tail)
                .arg(&self.load)
                .arg(&self.forces)
                .arg(&mut self.internal)
                .arg(&mut self.viscous)
                .arg(&mut self.out)
                .launch(grid(n))?;
            let lanes = self.maxima.len() as u32;
            s.launch_builder(&self.reduce)
                .arg(&n)
                .arg(&lanes)
                .arg(&self.out)
                .arg(&mut self.maxima)
                .launch(grid(lanes))?;
        }
        // Retain a host RHS for the independent original-matrix check.
        let rhs = s.clone_dtoh(&self.out.slice(..n as usize))?;
        let maxima = s.clone_dtoh(&self.maxima)?;
        let trials = if hinges.is_empty() {
            vec![]
        } else {
            s.clone_dtoh(&self.trial)?
        };
        s.synchronize()?;
        stats.device_to_host_bytes +=
            8 * u64::from(n) + 24 * maxima.len() as u64 + 48 * hinges.len() as u64;
        stats.equilibrium_evaluations += 1;
        let mut springs = Vec::with_capacity(hinges.len());
        for (spring, [plastic, dissipated, rotation, moment, tangent, cumulative]) in
            hinges.iter().zip(trials)
        {
            ensure!(
                moment.is_finite()
                    && tangent.is_finite()
                    && dissipated.is_finite()
                    && cumulative.is_finite(),
                "nonfinite response at spring {}",
                spring.id
            );
            springs.push(SpringTrial {
                state: SpringState {
                    plastic,
                    dissipated,
                    cumulative,
                },
                rotation,
                moment,
                tangent,
            });
        }
        let mut worst = (0., 0);
        let mut residual_inf = 0_f64;
        // Lanes are strided. Resolve ties in original equation order.
        for [norm, ratio, index] in maxima {
            let i = index as usize;
            if ratio > worst.0 || (ratio == worst.0 && i < worst.1) {
                worst = (ratio, i);
            }
            residual_inf = residual_inf.max(norm);
        }
        ensure!(
            worst.0.is_finite(),
            "nonfinite residual at equation {}",
            worst.1
        );
        // Work and energy need the full forces only at acceptance.
        let (internal, viscous) = if worst.0 <= 1. {
            stats.device_to_host_bytes += 16 * u64::from(n);
            let pair = (s.clone_dtoh(&self.internal)?, s.clone_dtoh(&self.viscous)?);
            s.synchronize()?;
            pair
        } else {
            (vec![], vec![])
        };
        Ok(Balance {
            rhs,
            internal,
            viscous,
            springs,
            worst,
            residual_inf,
        })
    }
}

impl Lu {
    /// Called on the same step immediately after a failed equilibrium test.
    /// The residual kernel wrote the exact load also returned to the host.
    pub(in crate::structure) fn start_resident(&mut self, rhs: &[f64]) -> Result<()> {
        if let super::Anchor::Sparse(blocks) = &mut self.anchor {
            let op = self.equilibrium.as_ref().unwrap();
            blocks.start(rhs, Some(&op.out), &mut self.rhs, &mut self.device.stats)?;
        }
        Ok(())
    }

    // Only called immediately after checked_solve succeeded. Its verified
    // correction is still in rhs, on this same worker stream.
    pub(in crate::structure) fn increment(
        &mut self,
        h: f64,
        refined: bool,
        was_refined: bool,
    ) -> Result<()> {
        let op = self.equilibrium.as_mut().unwrap();
        let n = op.q.len() as u32;
        let mode = u32::from(refined) + u32::from(was_refined);
        let s = self.device.handle.stream();
        unsafe {
            s.launch_builder(&op.increment)
                .arg(&n)
                .arg(&mode)
                .arg(&(2. / h))
                .arg(&(4. / (h * h)))
                .arg(&self.rhs)
                .arg(&mut op.q)
                .arg(&mut op.v)
                .arg(&mut op.a)
                .arg(&mut op.tail)
                .launch(LaunchConfig::for_num_elems(n))?;
        }
        Ok(())
    }

    pub(in crate::structure) fn read_iterate(
        &mut self,
        q: &mut [f64],
        rates: Option<(&mut [f64], &mut [f64])>,
    ) -> Result<()> {
        let op = self.equilibrium.as_ref().unwrap();
        let s = self.device.handle.stream();
        s.memcpy_dtoh(&op.q, q)?;
        self.device.stats.device_to_host_bytes += 8 * q.len() as u64;
        if let Some((v, a)) = rates {
            s.memcpy_dtoh(&op.v, v)?;
            s.memcpy_dtoh(&op.a, a)?;
            self.device.stats.device_to_host_bytes += 16 * q.len() as u64;
        }
        s.synchronize()?;
        Ok(())
    }

    pub(in crate::structure) fn balance(
        &mut self,
        model: &Model,
        f: &Forces,
        x: &Iterate,
        first: bool,
    ) -> Result<Balance> {
        if self.equilibrium.is_none() {
            self.equilibrium = Some(Box::new(Equilibrium::new(
                &mut self.device,
                &self.module,
                model,
                f,
            )?));
        }
        self.equilibrium
            .as_mut()
            .unwrap()
            .evaluate(&mut self.device, model, x, first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::model::Input;
    use mechanics::structure::add_correction;

    #[test]
    fn compensated_rows_reset_stale_tails_and_reject_nonfinite_inertia() {
        let input: Input = serde_json::from_str(include_str!(
            "../../../benchmarks/seismic/s1-nonlinear.json"
        ))
        .unwrap();
        let mut model = input.compile().unwrap();
        // Also exercise an elastic operator with no trial kernel or hinges.
        model.effects = Default::default();
        let s = &model.system;
        let n = s.graph.ncols();
        let f = s.forces([0.03, 0.0012]);
        let mut lu = Lu::new(s, None, true).unwrap();
        let initial = lu.stats().allocated_bytes;
        let expected = Size::new(&model).bytes();
        let mut q: Vec<_> = (0..n).map(|i| (i as f64 + 0.11).sin()).collect();
        let mut v: Vec<_> = (0..n).map(|i| 5.1 * (i as f64).cos()).collect();
        let mut a = vec![0.; n];
        let mut low = vec![[0.; 2]; n];
        let load = vec![0.; n];
        let h = 0.0125;
        for i in 0..5 {
            let precision = [
                Precision::Ordinary,
                Precision::Compensated,
                Precision::Refined,
                Precision::Refined,
                Precision::Ordinary,
            ][i];
            if i == 4 {
                a[0] = f64::NAN;
            }
            let x = Iterate {
                q: &q,
                v: &v,
                a: &a,
                load: &load,
                prev: &[],
                tail: &[],
                precision,
                rtol: 1e-12,
            };
            let result = lu.balance(&model, &f, &x, i == 0 || i == 4);
            if i == 4 {
                assert!(result
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("nonfinite residual"));
                break;
            }
            let b = result.unwrap();
            let (internal, viscous) = match precision {
                Precision::Ordinary => f.apply(&q, &v),
                Precision::Compensated => f.compensated(&q, &v),
                Precision::Refined => f.refined(&q, &v, &low),
            };
            let inertia = s.inertia(&a);
            let mut worst = (0., 0);
            for j in 0..n {
                let r = -internal[j] - viscous[j] - inertia[j];
                assert_eq!(r, b.rhs[j]);
                let scale = internal[j].abs() + viscous[j].abs() + inertia[j].abs();
                let ratio = r.abs() / (1e-7 + 1e-12 * scale);
                if ratio > worst.0 {
                    worst = (ratio, j);
                }
            }
            assert_eq!(worst, b.worst);
            let dq = vec![2_f64.powi(-55); n];
            lu.device
                .handle
                .stream()
                .memcpy_htod(&dq, &mut lu.rhs)
                .unwrap();
            lu.increment(h, i > 0, i > 1).unwrap();
            for j in 0..n {
                if i == 0 {
                    q[j] += dq[j];
                    v[j] += 2. / h * dq[j];
                } else {
                    add_correction(&mut q[j], &mut low[j][0], dq[j]);
                    add_correction(&mut v[j], &mut low[j][1], 2. / h * dq[j]);
                }
                a[j] += 4. / (h * h) * dq[j];
            }
        }
        // A lower equation in the last lane must win over a later row
        // scanned by lane zero, for both equal finite ratios and errors.
        let zero = vec![0.; n];
        let stride = n.div_ceil(64);
        assert!(stride > 1 && stride < n);
        for value in [1., f64::INFINITY] {
            let mut load = zero.clone();
            load[stride - 1] = value;
            load[stride] = -value;
            let x = Iterate {
                q: &zero,
                v: &zero,
                a: &zero,
                load: &load,
                prev: &[],
                tail: &[],
                precision: Precision::Ordinary,
                rtol: 1e-12,
            };
            let result = lu.balance(&model, &f, &x, true);
            if value.is_finite() {
                let b = result.unwrap();
                assert_eq!(b.worst.1, stride - 1);
                assert_eq!(b.residual_inf, 1.);
            } else {
                assert_eq!(
                    result.err().unwrap().to_string(),
                    format!("nonfinite residual at equation {}", stride - 1)
                );
            }
        }
        assert_eq!(lu.stats().allocated_bytes, initial + expected);
        assert!(lu.restart(false, true));
        assert_eq!(lu.stats().allocated_bytes, initial);
        assert_eq!(lu.stats().equilibrium_evaluations, 0);
    }
}
