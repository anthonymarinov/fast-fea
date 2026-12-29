//! Exact row updates for a fixed graph and step size. Write A = A0 + E B,
//! with E selecting the rows affected by hinges and geometric stiffness.
//! For H = A0^-1 E and y = A0^-1 b, solve (I + B H) z = B y, then x = y - H z.
//! The reduced system always uses partial pivoting, even for elastic anchors.
use super::{budget, Anchor, Dense, Device, Rows};
use anyhow::{ensure, Result};
use cudarc::cublas::{sys::cublasOperation_t::CUBLAS_OP_N, Gemv, GemvConfig};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;

enum Columns {
    Pending,
    Sparse(Arc<CudaSlice<f64>>),
    Dense(CudaSlice<f64>),
}

impl Columns {
    fn get(&self) -> Result<&CudaSlice<f64>> {
        match self {
            Self::Pending => anyhow::bail!("missing CUDA influence columns"),
            Self::Sparse(h) => Ok(h),
            Self::Dense(h) => Ok(h),
        }
    }
}

pub(super) struct Update {
    n: u32,
    rank: u32,
    rows: Rows,
    changed: Vec<u32>,
    indices: CudaSlice<u32>,
    expanded: CudaSlice<f64>,
    expand: CudaFunction,
    hinges: CudaFunction,
    paired: bool,
    base: Vec<f64>,
    delta: Vec<f64>,
    ids: CudaSlice<u32>,
    ptr: CudaSlice<u32>,
    col: CudaSlice<u32>,
    values: CudaSlice<f64>,
    influence: Columns,
    rhs: CudaSlice<f64>,
    reduced: Dense,
    select: CudaFunction,
    project: CudaFunction,
    short: Option<CudaFunction>,
    pub step: Option<f64>,
    pub active: bool,
    initialized: bool,
}

fn projection(count: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (count.div_ceil(4), 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Update {
    pub fn new(
        device: &mut Device,
        module: &Arc<CudaModule>,
        rows: &Rows,
        n: usize,
        sparse: bool,
    ) -> Result<Self> {
        let rank = rows.ids.len();
        let entries = rows.positions.len();
        let reduced = Dense::new(device, rank)?;
        let s = device.handle.stream();
        let graph_bytes = 4 * (rank + rows.ptr.len() + entries);
        // Sparse H is built lazily only by the first reader of a given anchor.
        let private_columns = if sparse { 0 } else { n * rank };
        let bytes = graph_bytes + 4 * rank + 8 * (entries + private_columns + 2 * rank);
        budget(bytes, s.context().mem_get_info()?.0)?;
        device.stats.allocated_bytes += bytes;
        device.stats.host_to_device_bytes += graph_bytes as u64;
        device.stats.update_rows = rank;
        device.stats.update_entries = entries;
        Ok(Self {
            n: n as u32,
            rank: rank as u32,
            rows: rows.clone(),
            changed: Vec::with_capacity(rank),
            indices: s.alloc_zeros(rank)?,
            expanded: s.alloc_zeros(rank)?,
            paired: false,
            hinges: module.load_function("frame_hinges")?,
            expand: module.load_function("frame_expand")?,
            base: vec![0.; entries],
            delta: vec![0.; entries],
            ids: s.clone_htod(&rows.ids)?,
            ptr: s.clone_htod(&rows.ptr)?,
            col: s.clone_htod(&rows.col)?,
            values: s.alloc_zeros(entries)?,
            influence: if sparse {
                Columns::Pending
            } else {
                Columns::Dense(s.alloc_zeros(n * rank)?)
            },
            rhs: s.alloc_zeros(rank)?,
            reduced,
            select: module.load_function("frame_select")?,
            project: module.load_function("frame_project")?,
            short: rows
                .ptr
                .windows(2)
                .all(|p| p[1] - p[0] <= 8)
                .then(|| module.load_function("frame_project_short"))
                .transpose()?,
            step: None,
            active: false,
            initialized: false,
        })
    }

    pub fn clear_sparse(&mut self) {
        self.influence = Columns::Pending;
        self.initialized = false;
        self.active = false;
        self.step = None;
    }

    pub fn anchor(&mut self, values: &[f64], h: f64) {
        self.step = Some(h);
        self.active = false;
        self.initialized = false;
        for (v, &p) in self.base.iter_mut().zip(&self.rows.positions) {
            *v = values[p];
        }
    }

    fn size(&self) -> usize {
        if self.paired {
            self.changed.len() / 2
        } else {
            self.changed.len()
        }
    }

    pub fn factor(
        &mut self,
        d: &mut Device,
        full: &mut Anchor,
        values: &[f64],
        hinges: Option<&[crate::structure::condensed::Hinge]>,
    ) -> Result<i32> {
        // Reuse the row buffers. Disjoint active pairs need two indices
        // and one coefficient each, bounded by the original support.
        self.paired = hinges.is_some();
        if let Some(hinges) = hinges {
            self.changed.clear();
            ensure!(
                hinges.len() * 2 <= self.rank as usize,
                "invalid hinge count"
            );
            for (i, h) in hinges.iter().enumerate() {
                ensure!(
                    h.ends.iter().all(|&k| k < self.rank),
                    "invalid hinge column"
                );
                self.changed.extend_from_slice(&h.ends);
                self.delta[i] = h.change;
            }
        } else {
            self.rows
                .differences(&self.base, values, &mut self.delta, &mut self.changed);
        }
        let size = self.size();
        self.active = size != 0;
        if !self.active {
            return Ok(0);
        }
        if !self.initialized {
            let s = d.handle.stream().clone();
            let select = |columns: &mut CudaSlice<f64>| -> Result<()> {
                let mut call = s.launch_builder(&self.select);
                call.arg(&self.n)
                    .arg(&self.rank)
                    .arg(&self.ids)
                    .arg(columns);
                // One distinct unit vector per selected equation.
                unsafe {
                    call.launch(LaunchConfig::for_num_elems(self.rank))?;
                }
                Ok(())
            };
            match full {
                Anchor::Sparse(blocks) => {
                    self.influence =
                        Columns::Sparse(blocks.influence(d, &self.rows.ids, select)?);
                }
                Anchor::Pivoted(lu) => {
                    let Columns::Dense(columns) = &mut self.influence else {
                        anyhow::bail!("missing private influence buffer");
                    };
                    s.memset_zeros(columns)?;
                    select(columns)?;
                    d.solve(&lu.full, columns)?;
                    ensure!(d.status("getrs")? == 0, "cuSOLVER influence solve failed");
                    d.stats.influence_solves += 1;
                }
                Anchor::Empty => anyhow::bail!("missing CUDA anchor"),
            }
            self.initialized = true;
        }
        self.reduced.resize(d, size)?;
        let count = size as u32;
        let s = d.handle.stream();
        let coefficients = if self.paired { size } else { self.delta.len() };
        s.memcpy_htod(
            &self.changed,
            &mut self.indices.slice_mut(..self.changed.len()),
        )?;
        s.memcpy_htod(
            &self.delta[..coefficients],
            &mut self.values.slice_mut(..coefficients),
        )?;
        d.stats.host_to_device_bytes += (4 * self.changed.len() + 8 * coefficients) as u64;
        if self.paired {
            let mut call = s.launch_builder(&self.hinges);
            call.arg(&self.n)
                .arg(&count)
                .arg(&1u32)
                .arg(&self.reduced.pivots)
                .arg(&self.ids)
                .arg(&self.indices)
                .arg(&self.values)
                .arg(self.influence.get()?)
                .arg(&mut self.reduced.matrix);
            // All packed row indices lie in the allocated influence support.
            unsafe {
                call.launch(LaunchConfig::for_num_elems(count * count))?;
            }
            d.stats.hinge_factorizations += 1;
        } else {
            let mut call = s.launch_builder(self.short.as_ref().unwrap_or(&self.project));
            call.arg(&self.n).arg(&count);
            if self.short.is_none() {
                call.arg(&1u32);
            }
            call.arg(&self.indices)
                .arg(&self.ptr)
                .arg(&self.col)
                .arg(&self.values)
                .arg(self.influence.get()?);
            if self.short.is_none() {
                call.arg(&self.reduced.pivots);
            }
            call.arg(&mut self.reduced.matrix);
            // Both kernels write count² column-major entries. The short
            // kernel is eligible only if every CSR row has at most 8 terms.
            let config = if self.short.is_some() {
                LaunchConfig::for_num_elems(count * count)
            } else {
                projection(count * count)
            };
            unsafe {
                call.launch(config)?;
            }
        }
        if d.stats.reduced_factorizations == 0 {
            d.stats.reduced_rows_min = size;
        }
        d.stats.reduced_rows_min = d.stats.reduced_rows_min.min(size);
        d.stats.reduced_rows_max = d.stats.reduced_rows_max.max(size);
        d.stats.reduced_rows_total += size as u64;
        d.stats.reduced_factorizations += 1;
        d.factor(&mut self.reduced)
    }

    // Replaying all swaps per active row is quadratic. Bound that work
    // and keep cuSOLVER GETRS for larger reduced systems.
    pub fn uses_triangular_pair(&self) -> bool {
        self.size() <= 256
    }

    pub fn correct(&mut self, d: &mut Device, y: &mut CudaSlice<f64>) -> Result<()> {
        let count = self.size() as u32;
        let mode = if self.uses_triangular_pair() {
            2u32
        } else {
            0u32
        };
        if self.paired {
            let mut call = d.handle.stream().launch_builder(&self.hinges);
            call.arg(&self.n)
                .arg(&count)
                .arg(&mode)
                .arg(&self.reduced.pivots)
                .arg(&self.ids)
                .arg(&self.indices)
                .arg(&self.values)
                .arg(&*y)
                .arg(&mut self.rhs);
            unsafe {
                call.launch(LaunchConfig::for_num_elems(count))?;
            }
        } else {
            let mut call = d.handle.stream().launch_builder(&self.project);
            call.arg(&self.n)
                .arg(&count)
                .arg(&mode)
                .arg(&self.indices)
                .arg(&self.ptr)
                .arg(&self.col)
                .arg(&self.values)
                .arg(&*y)
                .arg(&self.reduced.pivots)
                .arg(&mut self.rhs);
            // One column of length n on input and length count on output.
            unsafe {
                call.launch(projection(count))?;
            }
        }
        if self.uses_triangular_pair() {
            self.reduced
                .triangular(d, &mut self.rhs.slice_mut(..count as usize))?;
            d.stats.reduced_triangular_pairs += 1;
        } else {
            d.solve(&self.reduced, &mut self.rhs.slice_mut(..count as usize))?;
        }
        let weights = if count == self.rank {
            &self.rhs
        } else {
            let s = d.handle.stream();
            s.memset_zeros(&mut self.expanded)?;
            let mut call = s.launch_builder(&self.expand);
            let paired = u32::from(self.paired);
            call.arg(&count)
                .arg(&paired)
                .arg(&self.indices)
                .arg(&self.rhs)
                .arg(&mut self.expanded);
            // Distinct sorted indices in [0, rank), one writer per entry.
            unsafe {
                call.launch(LaunchConfig::for_num_elems(count))?;
            }
            &self.expanded
        };
        d.stats.reduced_solves += 1;
        // y <- y - H z. H has rank contiguous columns of n entries.
        let cfg = GemvConfig {
            trans: CUBLAS_OP_N,
            m: self.n as i32,
            n: self.rank as i32,
            lda: self.n as i32,
            incx: 1,
            incy: 1,
            alpha: -1.,
            beta: 1.,
        };
        unsafe {
            d.blas.gemv(cfg, self.influence.get()?, weights, y)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::{cuda::Lu, linear::Assembly};

    #[test]
    fn short_projection_matches_warp_order_and_checks_the_width_boundary() {
        let n = 23;
        let mut a = Assembly::default();
        let unit = |i| vec![(i, 1.)];
        for i in 0..n {
            a.add(&unit(i), &unit(i), 4., 0.);
            if i > 0 {
                let edge = vec![(i, 1.), (i - 1, -1.)];
                a.add(&edge, &edge, 0.7, 0.);
            }
            for j in 0..9 {
                a.reserve(&unit(i), &unit(j));
            }
        }
        let s = a.finish(&vec![String::new(); n]).unwrap();
        for width in [8, 9] {
            let mut entries = vec![];
            for j in 0..width {
                for p in s.graph.col_range(j) {
                    let row = s.graph.row_idx()[p];
                    if row % 2 == 0 && j <= row / 2 {
                        entries.push(p);
                    }
                }
            }
            let rows = Rows::new(&s, entries);
            let mut lu = Lu::new(&s, Some(&rows), true).unwrap();
            assert_eq!(lu.update.as_ref().unwrap().short.is_some(), width == 8);
            let mut values = s.k.clone();
            for &pos in &rows.positions {
                if s.graph.row_idx()[pos] != 4 {
                    values[pos] += 0.25 * ((pos + 1) as f64).cos();
                }
            }
            let solution: Vec<_> = (0..n).map(|i| ((i + 1) as f64).sin()).collect();
            let rhs = s.multiply(&values, &solution);
            lu.factor(&s, &values, 0.5, Some(&s.k)).unwrap();
            let first = lu.checked_solve(&s, &values, &rhs, None).unwrap();
            assert!(first
                .iter()
                .zip(&solution)
                .all(|(a, b)| (a - b).abs() < 1e-12));
            let stream = lu.device.handle.stream();
            let result = || {
                stream
                    .clone_dtoh(&lu.update.as_ref().unwrap().reduced.matrix)
                    .unwrap()
            };
            let packed = result();
            lu.update.as_mut().unwrap().short = None;
            lu.factor(&s, &values, 0.5, None).unwrap();
            let second = lu.checked_solve(&s, &values, &rhs, None).unwrap();
            let general = lu
                .device
                .handle
                .stream()
                .clone_dtoh(&lu.update.as_ref().unwrap().reduced.matrix)
                .unwrap();
            assert_eq!(packed, general);
            assert_eq!(first, second);
            assert!(lu.stats().full_retry.is_none());
        }
    }
}
