//! Experimental hybrid solver. Upload only the unique CSC entries, then
//! scatter, factor with partial pivoting and backsolve on the same CUDA stream.
//! The CPU checks each answer against the original reduced sparse equations.
use super::linear::System;
use anyhow::{ensure, Context, Result};
use cudarc::{
    cusolver::{sys, DnHandle},
    driver::{
        CudaContext, CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
    },
    nvrtc::Ptx,
};
use serde::Serialize;
use std::sync::OnceLock;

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
}

pub struct Lu {
    handle: DnHandle,
    scatter: CudaFunction,
    n: i32,
    slots: CudaSlice<u32>,
    entries: CudaSlice<f64>,
    matrix: CudaSlice<f64>,
    work: CudaSlice<f64>,
    pivots: CudaSlice<i32>,
    rhs: CudaSlice<f64>,
    info: CudaSlice<i32>,
    pub stats: Stats,
}

fn budget(n: usize, entries: usize, workspace: usize, free: usize) -> Result<usize> {
    ensure!(
        (1..=MAX_EQUATIONS).contains(&n),
        "CUDA dense LU limited to {MAX_EQUATIONS} equations, received {n}"
    );
    let bytes = 8 * (n * n + workspace) + 12 * (entries + n) + 4;
    ensure!(
        bytes <= free,
        "CUDA dense LU needs {bytes} bytes for its buffers, only {free} available"
    );
    Ok(bytes)
}

pub fn validate_size(n: usize) -> Result<()> {
    budget(n, 0, 0, usize::MAX).map(|_| ())
}

impl Lu {
    pub fn new(s: &System) -> Result<Self> {
        let n = s.graph.ncols();
        let count = s.k.len();
        budget(n, count, 0, usize::MAX)?;
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        // The dynamic loader checks the installed CUDA libraries before using
        // cudarc's symbol accessors, which assume the libraries are present.
        ensure!(
            *AVAILABLE.get_or_init(|| unsafe {
                cudarc::driver::sys::is_culib_present() && sys::is_culib_present()
            }),
            "CUDA driver and cuSOLVER shared library are required"
        );
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let handle = DnHandle::new(stream.clone())?;
        let scatter = ctx
            .load_module(Ptx::from_src(include_str!(env!("FEA_PTX"))))?
            .load_function("frame_scatter")?;
        let free = ctx.mem_get_info()?.0;
        budget(n, count, 0, free)?;
        let mut matrix = stream.alloc_zeros::<f64>(n * n)?;
        let dim = n as i32;
        let mut lwork = 0;
        {
            let (a, _guard) = matrix.device_ptr_mut(&stream);
            // Column-major square storage with leading dimension n. The query
            // writes the required number of f64 entries to host memory.
            unsafe {
                sys::cusolverDnDgetrf_bufferSize(
                    handle.cu(),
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
        let size = budget(n, count, lwork as usize, free)?;
        let mut slots = vec![0u32; count];
        for j in 0..n {
            for p in s.graph.col_range(j) {
                slots[p] = (j * n + s.graph.row_idx()[p]) as u32;
            }
        }
        let slots = stream.clone_htod(&slots)?;
        Ok(Self {
            handle,
            scatter,
            n: dim,
            slots,
            matrix,
            entries: stream.alloc_zeros(count)?,
            work: stream.alloc_zeros(lwork as usize)?,
            pivots: stream.alloc_zeros(n)?,
            rhs: stream.alloc_zeros(n)?,
            info: stream.alloc_zeros(1)?,
            stats: Stats {
                device: ctx.name()?,
                allocated_bytes: size,
                host_to_device_bytes: (4 * count) as u64,
                ..Default::default()
            },
        })
    }

    fn status(&mut self, operation: &str) -> Result<()> {
        let mut info = [0i32];
        let stream = self.handle.stream();
        stream.memcpy_dtoh(&self.info, &mut info)?;
        stream.synchronize()?;
        self.stats.device_to_host_bytes += 4;
        self.stats.status_reads += 1;
        ensure!(
            info[0] >= 0,
            "cuSOLVER {operation} rejected argument {}",
            -info[0]
        );
        ensure!(
            info[0] == 0,
            "cuSOLVER {operation} singular pivot {}",
            info[0]
        );
        Ok(())
    }

    pub fn factor(&mut self, values: &[f64]) -> Result<()> {
        ensure!(
            values.len() == self.entries.len() && values.iter().all(|v| v.is_finite()),
            "invalid CUDA tangent"
        );
        let s = self.handle.stream();
        s.memset_zeros(&mut self.matrix)?;
        s.memcpy_htod(values, &mut self.entries)?;
        self.stats.host_to_device_bytes += std::mem::size_of_val(values) as u64;
        let count = values.len() as u32;
        let mut launch = s.launch_builder(&self.scatter);
        launch
            .arg(&count)
            .arg(&self.slots)
            .arg(&self.entries)
            .arg(&mut self.matrix);
        // The fixed graph has unique entries in [0,n*n). All device buffers
        // live in self until the host reads info on this same ordered stream.
        unsafe {
            launch.launch(LaunchConfig::for_num_elems(count))?;
        }
        {
            let (a, _a) = self.matrix.device_ptr_mut(s);
            let (w, _w) = self.work.device_ptr_mut(s);
            let (p, _p) = self.pivots.device_ptr_mut(s);
            let (i, _i) = self.info.device_ptr_mut(s);
            // Workspace was queried for these dimensions. Keep all n pivots.
            unsafe {
                sys::cusolverDnDgetrf(
                    self.handle.cu(),
                    self.n,
                    self.n,
                    a as *mut f64,
                    self.n,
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

    pub fn solve(&mut self, rhs: &[f64]) -> Result<Vec<f64>> {
        ensure!(
            rhs.len() == self.n as usize && rhs.iter().all(|v| v.is_finite()),
            "invalid CUDA right-hand side"
        );
        let s = self.handle.stream();
        s.memcpy_htod(rhs, &mut self.rhs)?;
        self.stats.host_to_device_bytes += std::mem::size_of_val(rhs) as u64;
        {
            let (a, _a) = self.matrix.device_ptr(s);
            let (p, _p) = self.pivots.device_ptr(s);
            let (b, _b) = self.rhs.device_ptr_mut(s);
            let (i, _i) = self.info.device_ptr_mut(s);
            // Solve one non-transposed system in place using the last accepted
            // LU and its pivot vector. The leading dimension is n for both.
            unsafe {
                sys::cusolverDnDgetrs(
                    self.handle.cu(),
                    sys::cublasOperation_t::CUBLAS_OP_N,
                    self.n,
                    1,
                    a as *const f64,
                    self.n,
                    p as *const i32,
                    b as *mut f64,
                    self.n,
                    i as *mut i32,
                )
            }
            .result()
            .context("cuSOLVER solve")?;
        }
        let answer = s.clone_dtoh(&self.rhs)?;
        self.stats.device_to_host_bytes += std::mem::size_of_val(rhs) as u64;
        self.stats.solves += 1;
        self.status("getrs")?;
        Ok(answer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::linear::Assembly;
    #[test]
    fn device_lu_pivots_reuses_factors_and_detects_singularity() {
        assert!(budget(100, 100, 100, 64).is_err());
        assert!(budget(4097, 1, 1, usize::MAX).is_err());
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
        let mut lu = Lu::new(&s).unwrap();
        lu.factor(&[0., 2., 1., 3.]).unwrap();
        assert_eq!(lu.solve(&[2., 8.]).unwrap(), [1., 2.]);
        assert_eq!(lu.solve(&[-1., 1.]).unwrap(), [2., -1.]);
        assert!(lu
            .factor(&[1.; 4])
            .unwrap_err()
            .to_string()
            .contains("singular"));
    }
}
