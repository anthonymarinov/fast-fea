//! Hybrid CUDA history solver. Factor a full anchor tangent, then update
//! only the nonlinear rows. The original CSC equations check every solution.
mod admission;
mod blocks;
mod equilibrium;
mod update;
use super::condensed::Rows;
use super::linear::System;
pub(super) use admission::Admission;
use anyhow::{ensure, Context, Result};
use blocks::Blocks;
pub use blocks::Plans;
use cudarc::driver::CudaModule;
use cudarc::{
    cublas::{sys as blas, CudaBlas},
    cusolver::{sys, DnHandle},
    driver::{
        CudaContext, CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
    },
    nvrtc::Ptx,
};
use serde::Serialize;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Instant;
use update::Update;

const MAX_EQUATIONS: usize = 4096;

/// Host wall measurements. Some setup calls enqueue asynchronous work.
/// Keep timers separate from the deterministic device counters.
#[derive(Copy, Clone, Serialize, Default)]
pub(super) struct Setup {
    device_init_s: f64,
    plan_build_s: f64,
    prepared_plans: u32,
    block_upload_s: f64,
    influence_build_s: f64,
    cache_wait_s: f64,
}

#[derive(Serialize, Default)]
pub struct Stats {
    #[serde(skip)]
    pub(super) setup: Setup,
    device: String,
    allocated_bytes: usize,
    cache_bytes_added: usize,
    block_upload_bytes: u64,
    influence_cache_hits: u64,
    host_to_device_bytes: u64,
    device_to_host_bytes: u64,
    pub(super) factorizations: u64,
    solves: u64,
    pub(super) status_reads: u64,
    status_batches: u64,
    permutation_builds: u64,
    triangular_solves: u64,
    early_solves: u64,
    resident_loads: u64,
    pub(super) equilibrium_evaluations: u64,
    graph_builds: u64,
    graph_launches: u64,
    sparse_anchors: u64,
    plan_cache_hits: u64,
    block_groups: usize,
    block_stages: usize,
    block_entries: usize,
    workspace_reused: bool,
    update_rows: usize,
    update_entries: usize,
    pub(super) hinge_factorizations: u64,
    reduced_factorizations: u64,
    reduced_rows_total: u64,
    reduced_rows_max: usize,
    reduced_rows_min: usize,
    pub(super) reduced_solves: u64,
    pub(super) reduced_triangular_pairs: u64,
    influence_solves: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) full_retry: Option<String>,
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

struct Pivoted {
    scatter: CudaFunction,
    slots: CudaSlice<u32>,
    entries: CudaSlice<f64>,
    full: Dense,
    permutation: Vec<usize>,
    permuted: Vec<f64>,
}

enum Anchor {
    Empty,
    Pivoted(Box<Pivoted>),
    Sparse(Box<Blocks>),
}

pub struct Lu {
    // Retire graph launches before releasing the module and RHS they use.
    anchor: Anchor,
    device: Device,
    module: Arc<CudaModule>,
    rhs: CudaSlice<f64>,
    update: Option<Update>,
    equilibrium: Option<Box<equilibrium::Equilibrium>>,
    sparse: bool,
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

pub(super) fn context() -> Result<Arc<CudaContext>> {
    // cudarc's presence probes immediately unload each library. Keep the
    // handles until process exit so that probing cuSOLVER and its cuBLAS
    // dependencies does not repeat their initialization on first use.
    static LIBRARIES: OnceLock<Option<[libloading::Library; 3]>> = OnceLock::new();
    let libraries = LIBRARIES.get_or_init(|| {
        let load = |names: &[&str]| {
            names
                .iter()
                .flat_map(|name| cudarc::get_lib_name_candidates(name))
                // Use exactly the library names and search order of cudarc.
                .find_map(|path| unsafe { libloading::Library::new(path) }.ok())
        };
        Some([
            load(&["cuda", "nvcuda"])?,
            load(&["cusolver"])?,
            load(&["cublas"])?,
        ])
    });
    ensure!(
        libraries.is_some(),
        "CUDA driver, cuBLAS and cuSOLVER shared libraries are required"
    );
    Ok(CudaContext::new(0)?)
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

    fn solve(&mut self, lu: &Dense, rhs: &mut impl DevicePtrMut<f64>) -> Result<()> {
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
    fn workspace(device: &Device, matrix: &mut CudaSlice<f64>, dim: i32) -> Result<i32> {
        let stream = device.handle.stream();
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
        Ok(lwork)
    }

    /// Factor a packed leading square in the original allocation. Query
    /// the library for each new size rather than assuming workspace
    /// requirements are monotonic across algorithm boundaries.
    fn resize(&mut self, device: &mut Device, size: usize) -> Result<()> {
        ensure!(
            (1..=self.pivots.len()).contains(&size),
            "invalid reduced order"
        );
        if size != self.n as usize {
            let needed = Self::workspace(device, &mut self.matrix, size as i32)? as usize;
            if needed > self.work.len() {
                let s = device.handle.stream();
                budget(8 * needed, s.context().mem_get_info()?.0)?;
                let work = s.alloc_zeros(needed)?;
                device.stats.allocated_bytes += 8 * (needed - self.work.len());
                self.work = work;
            }
            self.n = size as i32;
        }
        Ok(())
    }

    fn new(device: &mut Device, n: usize) -> Result<Self> {
        validate_size(n)?;
        let stream = device.handle.stream();
        let free = stream.context().mem_get_info()?.0;
        let bytes = 8 * n * n + 4 * n;
        budget(bytes, free)?;
        let mut matrix = stream.alloc_zeros::<f64>(n * n)?;
        let dim = n as i32;
        let lwork = Self::workspace(device, &mut matrix, dim)?;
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

impl Pivoted {
    fn new(device: &mut Device, module: &Arc<CudaModule>, s: &System) -> Result<Self> {
        let n = s.graph.ncols();
        let count = s.k.len();
        validate_size(n)?;
        let stream = device.handle.stream().clone();
        budget(12 * count, stream.context().mem_get_info()?.0)?;
        device.stats.allocated_bytes += 12 * count;
        device.stats.host_to_device_bytes += (4 * count) as u64;
        let mut slots = vec![0u32; count];
        for j in 0..n {
            for p in s.graph.col_range(j) {
                slots[p] = (j * n + s.graph.row_idx()[p]) as u32;
            }
        }
        let slots = stream.clone_htod(&slots)?;
        let entries = stream.alloc_zeros(count)?;
        Ok(Self {
            scatter: module.load_function("frame_scatter")?,
            full: Dense::new(device, n)?,
            slots,
            entries,
            permutation: Vec::new(),
            permuted: vec![0.; n],
        })
    }

    fn factor(&mut self, device: &mut Device, values: &[f64]) -> Result<()> {
        let s = device.handle.stream();
        s.memset_zeros(&mut self.full.matrix)?;
        s.memcpy_htod(values, &mut self.entries)?;
        device.stats.host_to_device_bytes += std::mem::size_of_val(values) as u64;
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
        let pivot = device.factor(&mut self.full)?;
        ensure!(pivot == 0, "cuSOLVER getrf singular pivot {pivot}");
        let stream = device.handle.stream();
        let pivots = stream.clone_dtoh(&self.full.pivots)?;
        stream.synchronize()?;
        self.permutation = permutation(&pivots)?;
        device.stats.permutation_builds += 1;
        device.stats.device_to_host_bytes += (4 * pivots.len()) as u64;
        Ok(())
    }

    fn solve(
        &mut self,
        device: &mut Device,
        rhs: &[f64],
        buffer: &mut CudaSlice<f64>,
    ) -> Result<()> {
        for (dst, &index) in self.permuted.iter_mut().zip(&self.permutation) {
            *dst = rhs[index];
        }
        let stream = device.handle.stream();
        stream.memcpy_htod(&self.permuted, buffer)?;
        self.full.triangular(device, buffer)?;
        device.stats.triangular_solves += 2;
        Ok(())
    }
}

impl Dense {
    /// The caller has already applied the one-based GETRF pivots to b.
    fn triangular(&self, device: &Device, buffer: &mut impl DevicePtrMut<f64>) -> Result<()> {
        ensure!(
            buffer.len() == self.n as usize,
            "invalid triangular RHS length"
        );
        let stream = device.handle.stream();
        use blas::{cublasDiagType_t::*, cublasFillMode_t::*, cublasOperation_t::CUBLAS_OP_N};
        let (a, _a) = self.matrix.device_ptr(stream);
        let (x, _x) = buffer.device_ptr_mut(stream);
        let n = self.n;
        // PA = LU. The lower triangle has implicit unit diagonal, the
        // upper triangle owns the diagonal. Both solves run in place.
        for (triangle, diagonal) in [
            (CUBLAS_FILL_MODE_LOWER, CUBLAS_DIAG_UNIT),
            (CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT),
        ] {
            unsafe {
                blas::cublasDtrsv_v2(
                    *device.blas.handle(),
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
        }
        Ok(())
    }
}

impl Lu {
    pub fn new(s: &System, rows: Option<&Rows>, sparse: bool) -> Result<Self> {
        let n = s.graph.ncols();
        if !sparse {
            validate_size(n)?;
        }
        if let Some(rows) = rows {
            rows.check_storage(n)?;
        }
        let start = Instant::now();
        let ctx = context()?;
        // Mutable buffers use one stream per worker. The only cross-stream
        // reads are immutable sparse operators and influence columns. Blocks
        // synchronizes before publication and on release, even on errors.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let module = ctx.load_module(Ptx::from_src(include_str!(env!("FEA_PTX"))))?;
        let bytes = 8 * n + 4;
        budget(bytes, ctx.mem_get_info()?.0)?;
        let mut device = Device {
            handle: DnHandle::new(stream.clone())?,
            blas: CudaBlas::new(stream.clone())?,
            info: stream.alloc_zeros(1)?,
            stats: Stats {
                device: ctx.name()?,
                allocated_bytes: bytes,
                ..Default::default()
            },
        };
        let rhs = stream.alloc_zeros(n)?;
        let update = rows
            .map(|rows| Update::new(&mut device, &module, rows, n, sparse))
            .transpose()?;
        device.stats.setup.device_init_s = start.elapsed().as_secs_f64();
        Ok(Self {
            device,
            module,
            rhs,
            anchor: Anchor::Empty,
            equilibrium: None,
            update,
            sparse,
        })
    }

    /// Workspaces are scoped to one model and worker. A new motion may
    /// change damping, gravity or integration settings even at identical h.
    pub fn restart(&mut self, condensed: bool, sparse: bool) -> bool {
        if self.update.is_some() != condensed
            || self.sparse != sparse
            || self.device.stats.full_retry.is_some()
        {
            return false;
        }
        self.clear_blocks();
        if let Some(u) = &mut self.update {
            u.step = None;
            u.active = false;
        }
        let stats = &mut self.device.stats;
        if let Some(op) = self.equilibrium.take() {
            stats.allocated_bytes -= op.bytes;
        }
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

    fn clear_blocks(&mut self) {
        if let Anchor::Sparse(blocks) = &self.anchor {
            self.device.stats.allocated_bytes -= blocks.bytes;
            self.anchor = Anchor::Empty;
            if let Some(u) = &mut self.update {
                u.clear_sparse();
            }
        }
    }

    fn retry_full(&mut self, s: &System, values: &[f64], reason: String) -> Result<()> {
        // If the dense fallback cannot fit, reject this correction without
        // disabling the sparse path for a possible smaller time step.
        ensure!(
            s.graph.ncols() <= MAX_EQUATIONS,
            "{reason}, dense CUDA retry limited to {MAX_EQUATIONS} equations"
        );
        self.device.stats.full_retry = Some(reason);
        self.factor_full(s, values)
    }

    fn factor_full(&mut self, s: &System, values: &[f64]) -> Result<()> {
        self.clear_blocks();
        if matches!(self.anchor, Anchor::Empty) {
            self.anchor =
                Anchor::Pivoted(Box::new(Pivoted::new(&mut self.device, &self.module, s)?));
        }
        let Anchor::Pivoted(lu) = &mut self.anchor else {
            unreachable!()
        };
        lu.factor(&mut self.device, values)
    }

    #[cfg(test)]
    pub fn factor(
        &mut self,
        s: &System,
        values: &[f64],
        h: f64,
        elastic: Option<&[f64]>,
    ) -> Result<()> {
        self.factor_update(s, values, h, elastic, None)
    }

    pub fn factor_update(
        &mut self,
        s: &System,
        values: &[f64],
        h: f64,
        elastic: Option<&[f64]>,
        hinges: Option<&[super::condensed::Hinge]>,
    ) -> Result<()> {
        ensure!(
            values.len() == s.k.len() && super::linear::finite(values),
            "invalid CUDA tangent"
        );
        if self.device.stats.full_retry.is_some() {
            return self.factor_full(s, values);
        }
        if let Some(base) = elastic {
            self.clear_blocks();
            let rank = self.device.stats.update_rows;
            let blocks = Blocks::new(&mut self.device, &self.module, s, base, h, rank)?;
            self.anchor = Anchor::Sparse(Box::new(blocks));
            if let Some(u) = &mut self.update {
                u.anchor(base, h);
            }
        }
        if let Some(u) = &mut self.update {
            if u.step == Some(h) {
                let pivot = u.factor(&mut self.device, &mut self.anchor, values, hinges)?;
                if pivot == 0 {
                    return Ok(());
                }
                return self.retry_full(s, values, format!("singular reduced pivot {pivot}"));
            } else {
                ensure!(!self.sparse, "missing elastic anchor for new step");
                u.anchor(values, h);
            }
        } else if self.sparse {
            return Ok(());
        }
        self.factor_full(s, values)
    }

    pub fn start_correction(&mut self, rhs: &[f64]) -> Result<()> {
        if let Anchor::Sparse(blocks) = &mut self.anchor {
            blocks.start(rhs, None, &mut self.rhs, &mut self.device.stats)?;
        }
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64]) -> Result<Vec<f64>> {
        match &mut self.anchor {
            Anchor::Pivoted(lu) => {
                ensure!(
                    rhs.len() == self.rhs.len() && crate::structure::linear::finite(rhs),
                    "invalid CUDA right-hand side"
                );
                lu.solve(&mut self.device, rhs, &mut self.rhs)?;
                self.device.stats.host_to_device_bytes += std::mem::size_of_val(rhs) as u64;
            }
            Anchor::Sparse(blocks) => blocks.apply(rhs, &mut self.rhs, &mut self.device.stats)?,
            Anchor::Empty => anyhow::bail!("missing CUDA factor"),
        }
        let reduced = self
            .update
            .as_mut()
            .filter(|u| u.active && self.device.stats.full_retry.is_none());
        let check_status = if let Some(u) = reduced {
            u.correct(&mut self.device, &mut self.rhs)?;
            !u.uses_triangular_pair()
        } else {
            false
        };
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

    pub fn checked_solve(
        &mut self,
        s: &System,
        values: &[f64],
        rhs: &[f64],
        mut timer: Option<&mut f64>,
    ) -> Result<Vec<f64>> {
        let result = s.check_solution(values, rhs, self.solve(rhs)?, timer.as_deref_mut());
        if let Err(err) = &result {
            if (self.sparse || self.update.as_ref().is_some_and(|u| u.active))
                && self.device.stats.full_retry.is_none()
            {
                self.retry_full(s, values, err.to_string())?;
                return s.check_solution(values, rhs, self.solve(rhs)?, timer);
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
        let mut lu = Lu::new(&s, None, false).unwrap();
        lu.factor(&s, &[0., 2., 1., 3.], 0., None).unwrap();
        assert_eq!(lu.solve(&[2., 8.]).unwrap(), [1., 2.]);
        assert_eq!(lu.solve(&[-1., 1.]).unwrap(), [2., -1.]);
        assert!(lu
            .factor(&s, &[1.; 4], 0., None)
            .unwrap_err()
            .to_string()
            .contains("singular"));
    }

    #[test]
    fn reduced_projection_composes_repeated_swaps_on_scattered_rows() {
        let ids = [0, 2, 5];
        let mut a = Assembly::default();
        for i in 0..7 {
            a.add(&vec![(i, 1.)], &vec![(i, 1.)], 1., 0.);
        }
        for &i in &ids {
            for &j in &ids {
                a.reserve(&vec![(i, 1.)], &vec![(j, 1.)]);
            }
        }
        let s = a.finish(&vec![String::new(); 7]).unwrap();
        let rows = Rows::new(
            &s,
            (0..s.k.len())
                .filter(|&p| ids.contains(&s.graph.row_idx()[p]))
                .collect(),
        );
        let mut lu = Lu::new(&s, Some(&rows), true).unwrap();
        // Cycle three coordinates. The first two GETRF swaps both
        // target row 3, so composing in the wrong order changes the load.
        let mut values = s.k.clone();
        for shift in [1, 2] {
            for (i, &row) in ids.iter().enumerate() {
                for (j, &col) in ids.iter().enumerate() {
                    let p = s
                        .graph
                        .col_range(col)
                        .find(|&p| s.graph.row_idx()[p] == row)
                        .unwrap();
                    values[p] = f64::from((i + shift) % 3 == j);
                }
            }
            lu.factor(&s, &values, 1., (shift == 1).then_some(s.k.as_slice()))
                .unwrap();
            for x in [
                [1., -7., 3., 2., 5., 8., -1.],
                [-3., 0., 6., -2., 1., 9., 0.],
            ] {
                let b = s.multiply(&values, &x);
                assert_eq!(lu.checked_solve(&s, &values, &b, None).unwrap(), x);
            }
        }
        assert_eq!(lu.stats().reduced_triangular_pairs, 4);
        assert_eq!(lu.stats().status_reads, lu.stats().factorizations);
        assert!(lu.stats().full_retry.is_none());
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
        let mut lu = Lu::new(&s, Some(&rows), false).unwrap();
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
            lu.factor(&s, &values, h, None).unwrap();
            let rhs = s.multiply(&values, &expected);
            let x = lu.checked_solve(&s, &values, &rhs, None).unwrap();
            assert!(x.iter().zip(expected).all(|(x, y)| (x - y).abs() < 1e-12));
        }
        let stats = lu.stats();
        assert_eq!(stats.influence_solves, 2);
        assert_eq!(stats.reduced_factorizations, 3);
        assert_eq!(stats.factorizations, 6);
        assert!(stats.full_retry.is_none());
    }

    #[test]
    fn concurrent_sparse_readers_share_only_completed_device_data() {
        use std::sync::Barrier;
        // Multiple dependency bands require each stream to own its graph,
        // even though all readers share the same operator and columns.
        let n = 802;
        let mut a = Assembly::default();
        for i in 0..n {
            let j = (i + 1) % n;
            a.add(&vec![(i, 1.)], &vec![(i, 1.)], 5., 0.);
            let edge = vec![(i, 1.), (j, -1.)];
            a.add(&edge, &edge, 1., 0.);
        }
        let s = a.finish(&vec![String::new(); n]).unwrap();
        s.plans.get_or_init(Plans::default);
        let positions: Vec<_> = (0..9)
            .map(|j| {
                s.graph
                    .col_range(j)
                    .find(|&p| s.graph.row_idx()[p] == j)
                    .unwrap()
            })
            .collect();
        let rows = Rows::new(&s, positions);
        let start = Barrier::new(4);
        let results = std::thread::scope(|scope| {
            let run = |id: usize| {
                start.wait();
                let mut lu = Lu::new(&s, Some(&rows), true).unwrap();
                let mut values = s.k.clone();
                for pass in 0..8 {
                    let pos = rows.positions[(pass + id) % rows.ids.len()];
                    values[pos] += 0.5;
                    let expected: Vec<_> = (0..n).map(|j| ((j + pass + id) % 11) as f64).collect();
                    let rhs = s.multiply(&values, &expected);
                    if pass > 0 {
                        lu.start_correction(&rhs).unwrap();
                    }
                    lu.factor(&s, &values, 0.02, (pass == 0).then_some(&s.k))
                        .unwrap();
                    let x = lu.checked_solve(&s, &values, &rhs, None).unwrap();
                    assert!(x.iter().zip(&expected).all(|(x, y)| (x - y).abs() < 1e-12));
                    assert!(lu.stats().full_retry.is_none());
                }
                let g = lu.stats();
                assert_eq!(
                    (g.graph_builds, g.graph_launches, g.early_solves),
                    (1, 8, 7)
                );
                assert_eq!(g.triangular_solves, 16);
                [
                    g.plan_cache_hits,
                    g.influence_cache_hits,
                    g.influence_solves,
                    u64::from(g.block_upload_bytes != 0),
                ]
            };
            let readers: Vec<_> = (0..4).map(|i| scope.spawn(move || run(i))).collect();
            readers
                .into_iter()
                .map(|t| t.join().unwrap())
                .collect::<Vec<_>>()
        });
        let totals: [u64; 4] = std::array::from_fn(|i| results.iter().map(|r| r[i]).sum());
        assert_eq!(totals, [3, 3, 1, 1]);
    }

    #[test]
    fn shared_columns_require_the_same_row_ids_and_survive_the_builder() {
        let mut a = Assembly::default();
        let n = 8;
        for i in 0..n {
            a.add(&vec![(i, 1.)], &vec![(i, 1.)], 2. + i as f64, 0.);
        }
        let s = a.finish(&vec![String::new(); n]).unwrap();
        s.plans.get_or_init(Plans::default);
        // Same rank, different equations. A mismatched H would also cause
        // these solves to fall back to a dense factor.
        for (i, ids) in [vec![0, 2], vec![1, 3], vec![0, 2]].into_iter().enumerate() {
            let rows = Rows::new(&s, ids.clone());
            let mut lu = Lu::new(&s, Some(&rows), true).unwrap();
            lu.factor(&s, &s.k, 1., Some(&s.k)).unwrap();
            assert_eq!(
                lu.stats().influence_solves + lu.stats().influence_cache_hits,
                0
            );
            let mut values = s.k.clone();
            for j in ids {
                values[j] += (i + j + 1) as f64;
            }
            lu.factor(&s, &values, 1., None).unwrap();
            let rhs = s.multiply(&values, &[1.; 8]);
            let x = lu.checked_solve(&s, &values, &rhs, None).unwrap();
            assert!(x.iter().all(|x| (x - 1.).abs() < 1e-13));
            assert!(lu.stats().full_retry.is_none());
            assert_eq!(lu.stats().plan_cache_hits, u64::from(i > 0));
            assert_eq!(lu.stats().influence_cache_hits, u64::from(i == 2));
            assert_eq!(lu.stats().influence_solves, u64::from(i != 2));
            assert_eq!(lu.stats().cache_bytes_added > 0, i == 0);
            assert_eq!(lu.stats().block_upload_bytes > 0, i == 0);
        }
    }

    #[test]
    fn blocked_frame_exceeds_dense_limit_and_rejects_incomplete_updates() {
        let n = MAX_EQUATIONS + 5;
        let mut a = Assembly::default();
        for i in 0..n {
            let row = vec![(i, 1.)];
            a.add(&row, &row, 3., 0.);
            if i > 0 {
                let previous = vec![(i - 1, 1.)];
                a.add(&row, &previous, -1., 0.);
                a.add(&previous, &row, -1., 0.);
            }
        }
        let s = a.finish(&vec![String::new(); n]).unwrap();
        s.plans.get_or_init(Plans::default);
        let rows = Rows::new(&s, vec![1, s.k.len() - 1]);
        let mut lu = Lu::new(&s, Some(&rows), true).unwrap();
        let expected: Vec<_> = (0..n).map(|i| f64::from((i % 17) as u32) - 6.).collect();
        // Same step, changed damping. Exact matrix comparisons prevent
        // reuse of the original plan until its coefficients are restored.
        for scale in [1., 1.125, 1.] {
            let base: Vec<_> = s.k.iter().map(|v| scale * v).collect();
            let mut values = base.clone();
            values[1] += 0.4;
            values[s.k.len() - 1] -= 0.3;
            lu.factor(&s, &values, 1., Some(&base)).unwrap();
            let rhs = s.multiply(&values, &expected);
            let x = lu.checked_solve(&s, &values, &rhs, None).unwrap();
            assert!(x.iter().zip(&expected).all(|(x, y)| (x - y).abs() < 1e-12));
        }
        assert!(lu.stats().block_groups > 1);
        assert_eq!(lu.stats().plan_cache_hits, 1);
        assert_eq!(lu.stats().influence_solves, 2);
        assert_eq!(lu.stats().influence_cache_hits, 1);
        assert_eq!(lu.stats().permutation_builds, 0);
        let mut invalid = s.k.clone();
        invalid[0] += 1.;
        lu.factor(&s, &invalid, 1., None).unwrap();
        let rhs = s.multiply(&invalid, &expected);
        let err = lu
            .checked_solve(&s, &invalid, &rhs, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("linear residual") && err.contains("retry limited"),
            "{err}"
        );
        assert!(lu.stats().full_retry.is_none());
        lu.factor(&s, &s.k, 0.5, Some(&s.k)).unwrap();
        let rhs = s.multiply(&s.k, &expected);
        lu.checked_solve(&s, &s.k, &rhs, None).unwrap();
    }

    #[test]
    fn residual_failure_retries_full_lu_and_singular_update_is_rejected() {
        let mut a = Assembly::default();
        for i in 0..3 {
            a.add(&vec![(i, 1.)], &vec![(i, 1.)], 1., 0.);
        }
        let s = a.finish(&["a".into(), "b".into(), "c".into()]).unwrap();
        let rows = Rows::new(&s, vec![0]);
        let mut lu = Lu::new(&s, Some(&rows), false).unwrap();
        lu.factor(&s, &s.k, 1., None).unwrap();
        // Simulate an incomplete row map. The second changed diagonal must
        // be detected by the global residual before a correction is accepted.
        let v = [2., 3., 1.];
        lu.factor(&s, &v, 1., None).unwrap();
        assert_eq!(
            lu.checked_solve(&s, &v, &[2., 6., 3.], None).unwrap(),
            [1., 2., 3.]
        );
        assert!(lu
            .stats()
            .full_retry
            .as_deref()
            .unwrap()
            .contains("residual"));
        assert_eq!(lu.stats().solves, 2);
        let mut lu = Lu::new(&s, Some(&rows), false).unwrap();
        lu.factor(&s, &s.k, 1., None).unwrap();
        assert!(lu
            .factor(&s, &[0., 1., 1.], 1., None)
            .unwrap_err()
            .to_string()
            .contains("singular"));
        assert!(lu.stats().full_retry.as_deref().unwrap().contains("pivot"));
    }
}
