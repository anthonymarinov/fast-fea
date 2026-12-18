//! Hybrid CUDA history solver. Factor a full anchor tangent, then update
//! only the nonlinear rows. The original CSC equations check every solution.
mod update;
use super::condensed::Rows;
use super::linear::System;
use anyhow::{ensure, Context, Result};
use cudarc::{
    cublas::{sys as blas, CudaBlas},
    cusolver::{sys, DnHandle},
    driver::{
        CudaContext, CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
    },
    nvrtc::Ptx,
};
use serde::Serialize;
use std::sync::OnceLock;
use update::Update;

const MAX_EQUATIONS: usize = 4096;

#[derive(Serialize, Default)]
pub struct Stats {
    device: String,
    allocated_bytes: usize,
    host_to_device_bytes: u64,
    device_to_host_bytes: u64,
    factorizations: u64,
    solves: u64,
    status_reads: u64,
    status_batches: u64,
    permutation_builds: u64,
    triangular_solves: u64,
    workspace_reused: bool,
    update_rows: usize,
    update_entries: usize,
    reduced_factorizations: u64,
    reduced_solves: u64,
    influence_solves: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    full_retry: Option<String>,
}

struct Device {
    handle: DnHandle,
    blas: CudaBlas,
    info: CudaSlice<i32>,
    stats: Stats,
}

struct Dense {
    n: i32,
    matrix: CudaSlice<f64>,
    work: CudaSlice<f64>,
    pivots: CudaSlice<i32>,
}

pub struct Lu {
    device: Device,
    scatter: CudaFunction,
    slots: CudaSlice<u32>,
    entries: CudaSlice<f64>,
    full: Dense,
    rhs: CudaSlice<f64>,
    permutation: Vec<usize>,
    permuted: Vec<f64>,
    update: Option<Update>,
}

pub fn validate_size(n: usize) -> Result<()> {
    ensure!(
        (1..=MAX_EQUATIONS).contains(&n),
        "CUDA dense LU limited to {MAX_EQUATIONS} equations, received {n}"
    );
    Ok(())
}

fn budget(bytes: usize, free: usize) -> Result<()> {
    ensure!(
        bytes <= free,
        "CUDA LU needs {bytes} bytes for its buffers, only {free} available"
    );
    Ok(())
}

impl Device {
    fn status(&mut self, operation: &str) -> Result<i32> {
        let mut info = [0i32];
        let stream = self.handle.stream();
        stream.memcpy_dtoh(&self.info, &mut info)?;
        stream.synchronize()?;
        self.stats.device_to_host_bytes += 4;
        self.stats.status_reads += 1;
        self.stats.status_batches += 1;
        ensure!(
            info[0] >= 0,
            "cuSOLVER {operation} rejected argument {}",
            -info[0]
        );
        Ok(info[0])
    }

    fn factor(&mut self, lu: &mut Dense) -> Result<i32> {
        let s = self.handle.stream();
        {
            let (a, _a) = lu.matrix.device_ptr_mut(s);
            let (w, _w) = lu.work.device_ptr_mut(s);
            let (p, _p) = lu.pivots.device_ptr_mut(s);
            let (i, _i) = self.info.device_ptr_mut(s);
            // The workspace and n pivots belong to this matrix size.
            unsafe {
                sys::cusolverDnDgetrf(
                    self.handle.cu(),
                    lu.n,
                    lu.n,
                    a as *mut f64,
                    lu.n,
                    w as *mut f64,
                    p as *mut i32,
                    i as *mut i32,
                )
            }
            .result()
            .context("cuSOLVER LU")?;
        }
        self.stats.factorizations += 1;
        self.status("getrf")
    }

    fn solve(&mut self, lu: &Dense, rhs: &mut CudaSlice<f64>) -> Result<()> {
        let s = self.handle.stream();
        let columns = rhs.len() / lu.n as usize;
        ensure!(
            columns > 0 && columns * lu.n as usize == rhs.len(),
            "invalid CUDA RHS layout"
        );
        {
            let (a, _a) = lu.matrix.device_ptr(s);
            let (p, _p) = lu.pivots.device_ptr(s);
            let (b, _b) = rhs.device_ptr_mut(s);
            let (i, _i) = self.info.device_ptr_mut(s);
            // RHS is a column-major n by columns array, solved in place.
            unsafe {
                sys::cusolverDnDgetrs(
                    self.handle.cu(),
                    sys::cublasOperation_t::CUBLAS_OP_N,
                    lu.n,
                    columns as i32,
                    a as *const f64,
                    lu.n,
                    p as *const i32,
                    b as *mut f64,
                    lu.n,
                    i as *mut i32,
                )
            }
            .result()
            .context("cuSOLVER solve")?;
        }
        Ok(())
    }
}

/// Compose the ordered, one-based GETRF row swaps once. Each RHS is then
/// gathered directly into the host transfer buffer in the pivoted order.
fn permutation(pivots: &[i32]) -> Result<Vec<usize>> {
    let mut order: Vec<_> = (0..pivots.len()).collect();
    for (i, &pivot) in pivots.iter().enumerate() {
        ensure!(
            pivot > i as i32 && pivot <= pivots.len() as i32,
            "invalid CUDA pivot {pivot} at row {i}"
        );
        order.swap(i, pivot as usize - 1);
    }
    Ok(order)
}

impl Dense {
    fn new(device: &mut Device, n: usize) -> Result<Self> {
        validate_size(n)?;
        let stream = device.handle.stream();
        let free = stream.context().mem_get_info()?.0;
        let bytes = 8 * n * n + 4 * n;
        budget(bytes, free)?;
        let mut matrix = stream.alloc_zeros::<f64>(n * n)?;
        let dim = n as i32;
        let mut lwork = 0;
        {
            let (a, _guard) = matrix.device_ptr_mut(stream);
            // Query in f64 entries for this column-major square matrix.
            unsafe {
                sys::cusolverDnDgetrf_bufferSize(
                    device.handle.cu(),
                    dim,
                    dim,
                    a as *mut f64,
                    dim,
                    &mut lwork,
                )
            }
            .result()
            .context("cuSOLVER workspace query")?;
        }
        ensure!(lwork > 0, "invalid cuSOLVER workspace");
        let total = bytes + 8 * lwork as usize;
        budget(total, free)?;
        device.stats.allocated_bytes += total;
        Ok(Self {
            n: dim,
            matrix,
            work: stream.alloc_zeros(lwork as usize)?,
            pivots: stream.alloc_zeros(n)?,
        })
    }
}

impl Lu {
    pub fn new(s: &System, rows: Option<&Rows>) -> Result<Self> {
        let n = s.graph.ncols();
        let count = s.k.len();
        validate_size(n)?;
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        ensure!(
            *AVAILABLE.get_or_init(|| unsafe {
                cudarc::driver::sys::is_culib_present()
                    && sys::is_culib_present()
                    && blas::is_culib_present()
            }),
            "CUDA driver, cuBLAS and cuSOLVER shared libraries are required"
        );
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let module = ctx.load_module(Ptx::from_src(include_str!(env!("FEA_PTX"))))?;
        let bytes = 12 * count + 8 * n + 4;
        budget(bytes, ctx.mem_get_info()?.0)?;
        let mut device = Device {
            handle: DnHandle::new(stream.clone())?,
            blas: CudaBlas::new(stream.clone())?,
            info: stream.alloc_zeros(1)?,
            stats: Stats {
                device: ctx.name()?,
                allocated_bytes: bytes,
                host_to_device_bytes: (4 * count) as u64,
                ..Default::default()
            },
        };
        let mut slots = vec![0u32; count];
        for j in 0..n {
            for p in s.graph.col_range(j) {
                slots[p] = (j * n + s.graph.row_idx()[p]) as u32;
            }
        }
        let slots = stream.clone_htod(&slots)?;
        let entries = stream.alloc_zeros(count)?;
        let rhs = stream.alloc_zeros(n)?;
        let full = Dense::new(&mut device, n)?;
        let update = rows
            .map(|rows| Update::new(&mut device, &module, rows, n))
            .transpose()?;
        Ok(Self {
            device,
            scatter: module.load_function("frame_scatter")?,
            slots,
            entries,
            full,
            rhs,
            permutation: Vec::new(),
            permuted: vec![0.; n],
            update,
        })
    }

    /// Workspaces are scoped to one model and worker. A new motion may
    /// change damping, gravity or integration settings even at identical h.
    pub fn restart(&mut self, condensed: bool) -> bool {
        if self.update.is_some() != condensed {
            return false;
        }
        if let Some(u) = &mut self.update {
            u.step = None;
            u.active = false;
        }
        let stats = &mut self.device.stats;
        *stats = Stats {
            device: std::mem::take(&mut stats.device),
            allocated_bytes: stats.allocated_bytes,
            update_rows: stats.update_rows,
            update_entries: stats.update_entries,
            workspace_reused: true,
            ..Default::default()
        };
        true
    }

    pub fn stats(&self) -> &Stats {
        &self.device.stats
    }

    fn factor_full(&mut self, values: &[f64]) -> Result<()> {
        let s = self.device.handle.stream();
        s.memset_zeros(&mut self.full.matrix)?;
        s.memcpy_htod(values, &mut self.entries)?;
        self.device.stats.host_to_device_bytes += std::mem::size_of_val(values) as u64;
        let count = values.len() as u32;
        let mut launch = s.launch_builder(&self.scatter);
        launch
            .arg(&count)
            .arg(&self.slots)
            .arg(&self.entries)
            .arg(&mut self.full.matrix);
        // The fixed graph has unique entries in [0,n*n).
        unsafe {
            launch.launch(LaunchConfig::for_num_elems(count))?;
        }
        let pivot = self.device.factor(&mut self.full)?;
        ensure!(pivot == 0, "cuSOLVER getrf singular pivot {pivot}");
        let stream = self.device.handle.stream();
        let pivots = stream.clone_dtoh(&self.full.pivots)?;
        stream.synchronize()?;
        self.permutation = permutation(&pivots)?;
        self.device.stats.permutation_builds += 1;
        self.device.stats.device_to_host_bytes += (4 * pivots.len()) as u64;
        Ok(())
    }

    pub fn factor(&mut self, values: &[f64], h: f64) -> Result<()> {
        ensure!(
            values.len() == self.entries.len() && values.iter().all(|v| v.is_finite()),
            "invalid CUDA tangent"
        );
        if let Some(u) = &mut self.update {
            if self.device.stats.full_retry.is_none() {
                if u.step == Some(h) {
                    let pivot = u.factor(&mut self.device, &self.full, values)?;
                    if pivot == 0 {
                        return Ok(());
                    }
                    self.device.stats.full_retry = Some(format!("singular reduced pivot {pivot}"));
                } else {
                    u.anchor(values, h);
                }
            }
        }
        self.factor_full(values)
    }

    fn solve(&mut self, rhs: &[f64]) -> Result<Vec<f64>> {
        ensure!(
            rhs.len() == self.rhs.len() && rhs.iter().all(|v| v.is_finite()),
            "invalid CUDA right-hand side"
        );
        for (dst, &index) in self.permuted.iter_mut().zip(&self.permutation) {
            *dst = rhs[index];
        }
        let stream = self.device.handle.stream();
        stream.memcpy_htod(&self.permuted, &mut self.rhs)?;
        self.device.stats.host_to_device_bytes += std::mem::size_of_val(rhs) as u64;
        {
            use blas::{cublasDiagType_t::*, cublasFillMode_t::*, cublasOperation_t::CUBLAS_OP_N};
            let (a, _a) = self.full.matrix.device_ptr(stream);
            let (x, _x) = self.rhs.device_ptr_mut(stream);
            let n = self.full.n;
            // PA = LU. The lower triangle has implicit unit diagonal, the
            // upper triangle owns the diagonal. Both solves run in place.
            for (triangle, diagonal) in [
                (CUBLAS_FILL_MODE_LOWER, CUBLAS_DIAG_UNIT),
                (CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT),
            ] {
                unsafe {
                    blas::cublasDtrsv_v2(
                        *self.device.blas.handle(),
                        triangle,
                        CUBLAS_OP_N,
                        diagonal,
                        n,
                        a as *const f64,
                        n,
                        x as *mut f64,
                        1,
                    )
                }
                .result()
                .context("cuBLAS triangular solve")?;
                self.device.stats.triangular_solves += 1;
            }
        }
        let reduced = self
            .update
            .as_mut()
            .filter(|u| u.active && self.device.stats.full_retry.is_none());
        let check_status = reduced.is_some();
        if let Some(u) = reduced {
            u.correct(&mut self.device, &mut self.rhs)?;
        }
        let stream = self.device.handle.stream();
        let answer = stream.clone_dtoh(&self.rhs)?;
        if check_status {
            ensure!(self.device.status("getrs")? == 0, "cuSOLVER solve failed");
        } else {
            stream.synchronize()?;
        }
        self.device.stats.device_to_host_bytes += std::mem::size_of_val(rhs) as u64;
        self.device.stats.solves += 1;
        Ok(answer)
    }

    pub fn checked_solve(&mut self, s: &System, values: &[f64], rhs: &[f64]) -> Result<Vec<f64>> {
        let result = s.check_solution(values, rhs, self.solve(rhs)?);
        if let Err(err) = &result {
            if self.update.as_ref().is_some_and(|u| u.active)
                && self.device.stats.full_retry.is_none()
            {
                self.device.stats.full_retry = Some(err.to_string());
                self.factor_full(values)?;
                return s.check_solution(values, rhs, self.solve(rhs)?);
            }
        }
        result
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::linear::Assembly;
    #[test]
    fn repeated_pivot_positions_are_composed_in_order() {
        assert_eq!(permutation(&[3, 3, 4, 4]).unwrap(), [2, 0, 3, 1]);
        for bad in [[1, 1], [0, 2], [3, 2]] {
            assert!(permutation(&bad).is_err());
        }
    }

    #[test]
    fn device_lu_pivots_reuses_factors_and_detects_singularity() {
        assert!(budget(100, 64).is_err());
        assert!(validate_size(4097).is_err());
        let mut a = Assembly::default();
        for i in 0..2 {
            for j in 0..2 {
                a.add(
                    &vec![(i, 1.)],
                    &vec![(j, 1.)],
                    if i == j { 2. } else { 1. },
                    0.,
                );
            }
        }
        let s = a.finish(&["x".into(), "y".into()]).unwrap();
        let mut lu = Lu::new(&s, None).unwrap();
        lu.factor(&[0., 2., 1., 3.], 0.).unwrap();
        assert_eq!(lu.solve(&[2., 8.]).unwrap(), [1., 2.]);
        assert_eq!(lu.solve(&[-1., 1.]).unwrap(), [2., -1.]);
        assert!(lu
            .factor(&[1.; 4], 0.)
            .unwrap_err()
            .to_string()
            .contains("singular"));
    }

    #[test]
    fn row_updates_reuse_influence_and_rebuild_after_a_cutback() {
        let mut a = Assembly::default();
        for i in 0..4 {
            for j in 0..4 {
                a.add(
                    &vec![(i, 1.)],
                    &vec![(j, 1.)],
                    if i == j { 5. } else { 1. },
                    0.,
                );
            }
        }
        let s = a
            .finish(&["a".into(), "b".into(), "c".into(), "d".into()])
            .unwrap();
        let rows = Rows::new(&s, vec![1, 3, 5, 11, 13]);
        let mut lu = Lu::new(&s, Some(&rows)).unwrap();
        let mut values = s.k.clone();
        let expected = [1., -2., 0.5, 4.];
        for (h, offset) in [
            (1., 0.),
            (1., 2.),
            (1., -3.),
            (1., 0.),
            (0.5, 5.),
            (0.5, 4.),
            (1., 3.),
        ] {
            // Change every diagonal when h changes. Within a step only two
            // rows change, including non-symmetric off-diagonal entries.
            for i in 0..4 {
                values[5 * i] = 5. / h;
            }
            values[1] = 1. + offset;
            values[11] = 1. - 2. * offset;
            lu.factor(&values, h).unwrap();
            let rhs = s.multiply(&values, &expected);
            let x = lu.checked_solve(&s, &values, &rhs).unwrap();
            assert!(x.iter().zip(expected).all(|(x, y)| (x - y).abs() < 1e-12));
        }
        let stats = lu.stats();
        assert_eq!(stats.influence_solves, 2);
        assert_eq!(stats.reduced_factorizations, 3);
        assert_eq!(stats.factorizations, 6);
        assert!(stats.full_retry.is_none());
    }

    #[test]
    fn residual_failure_retries_full_lu_and_singular_update_is_rejected() {
        let mut a = Assembly::default();
        for i in 0..3 {
            a.add(&vec![(i, 1.)], &vec![(i, 1.)], 1., 0.);
        }
        let s = a.finish(&["a".into(), "b".into(), "c".into()]).unwrap();
        let rows = Rows::new(&s, vec![0]);
        let mut lu = Lu::new(&s, Some(&rows)).unwrap();
        lu.factor(&s.k, 1.).unwrap();
        // Simulate an incomplete row map. The second changed diagonal must
        // be detected by the global residual before a correction is accepted.
        let v = [2., 3., 1.];
        lu.factor(&v, 1.).unwrap();
        assert_eq!(
            lu.checked_solve(&s, &v, &[2., 6., 3.]).unwrap(),
            [1., 2., 3.]
        );
        assert!(lu
            .stats()
            .full_retry
            .as_deref()
            .unwrap()
            .contains("residual"));
        assert_eq!(lu.stats().solves, 2);
        let mut lu = Lu::new(&s, Some(&rows)).unwrap();
        lu.factor(&s.k, 1.).unwrap();
        assert!(lu
            .factor(&[0., 1., 1.], 1.)
            .unwrap_err()
            .to_string()
            .contains("singular"));
        assert!(lu.stats().full_retry.as_deref().unwrap().contains("pivot"));
    }
}
