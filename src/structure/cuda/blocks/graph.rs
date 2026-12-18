//! A worker-local chain of triangular kernels. Explicit nodes avoid putting
//! the stream into capture mode while other workers initialize or tear down
//! CUDA libraries, which may synchronize the entire context.
use super::Blocks;
use anyhow::Result;
use cudarc::driver::{result, sys, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use std::{ffi::c_void, ptr, sync::Arc};

pub(super) struct CorrectionGraph {
    pub rhs: sys::CUdeviceptr,
    stream: Arc<CudaStream>,
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
}

impl Drop for CorrectionGraph {
    fn drop(&mut self) {
        let ctx = self.stream.context();
        // The parent synchronizes before retiring an installed graph. A
        // partially built graph has no launches and may have no executable.
        unsafe {
            if !self.exec.is_null() {
                ctx.record_err(result::graph::exec_destroy(self.exec));
            }
            ctx.record_err(result::graph::destroy(self.graph));
        }
    }
}

impl CorrectionGraph {
    pub fn new(blocks: &mut Blocks, buffer: &mut CudaSlice<f64>) -> Result<Self> {
        let stream = blocks.scratch.stream().clone();
        stream.context().bind_to_thread()?;
        let mut graph = ptr::null_mut();
        // Create a unique graph and immediately own it, including on errors.
        unsafe { sys::cuGraphCreate(&mut graph, 0).result()? };
        let mut sequence = Self {
            rhs: buffer.device_ptr_mut(&stream).0,
            stream: stream.clone(),
            graph,
            exec: ptr::null_mut(),
        };
        let scratch = blocks.scratch.device_ptr_mut(&stream).0;
        let op = &blocks.operator;
        let target = op.target.device_ptr(&stream).0;
        let offsets = op.ptr.device_ptr(&stream).0;
        let columns = op.col.device_ptr(&stream).0;
        let values = op.val.device_ptr(&stream).0;
        let cols = 1u32;
        let mut previous: sys::CUgraphNode = ptr::null_mut();
        for stage in &op.stages {
            let kernel = if stage.coupling {
                &blocks.coupling
            } else {
                &blocks.rows_single
            };
            let (x, y) = if stage.reads_rhs() {
                (sequence.rhs, scratch)
            } else {
                (scratch, sequence.rhs)
            };
            // CUDA copies the argument values at node insertion. Keep the
            // same four u32 scalars and six device pointers as block_rows.
            fn arg<T>(v: &T) -> *mut c_void {
                ptr::from_ref(v).cast_mut().cast()
            }
            let mut args = [
                arg(&blocks.n),
                arg(&stage.start),
                arg(&stage.rows),
                arg(&cols),
                arg(&target),
                arg(&offsets),
                arg(&columns),
                arg(&values),
                arg(&x),
                arg(&y),
            ];
            let cfg = stage.config(cols);
            let params = sys::CUDA_KERNEL_NODE_PARAMS {
                func: kernel.cu_function(),
                gridDimX: cfg.grid_dim.0,
                gridDimY: cfg.grid_dim.1,
                gridDimZ: cfg.grid_dim.2,
                blockDimX: cfg.block_dim.0,
                blockDimY: cfg.block_dim.1,
                blockDimZ: cfg.block_dim.2,
                sharedMemBytes: cfg.shared_mem_bytes,
                kernelParams: args.as_mut_ptr(),
                extra: ptr::null_mut(),
                kern: ptr::null_mut(),
                ctx: ptr::null_mut(),
            };
            let mut node = ptr::null_mut();
            let (deps, count) = if previous.is_null() {
                (ptr::null(), 0)
            } else {
                (ptr::from_ref(&previous), 1)
            };
            // Each node reads the preceding stage's output on the same
            // worker. All dependencies refer to nodes already in this graph.
            unsafe {
                sys::cuGraphAddKernelNode_v2(&mut node, graph, deps, count, &params).result()?
            };
            previous = node;
        }
        sequence.exec =
            unsafe { result::graph::instantiate(graph, sys::CUgraphInstantiate_flags(0))? };
        Ok(sequence)
    }

    pub fn launch(&self) -> Result<()> {
        self.stream.context().bind_to_thread()?;
        // Blocks retains the functions, operator and scratch. Lu retains
        // the checked RHS address and drops Blocks before freeing the RHS.
        unsafe { result::graph::launch(self.exec, self.stream.cu_stream())? };
        Ok(())
    }
}
