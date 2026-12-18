//! Exact row updates for a fixed graph and step size. Write A = A0 + E B,
//! with E selecting the rows affected by hinges and geometric stiffness.
//! For H = A0^-1 E and y = A0^-1 b, solve (I + B H) z = B y, then x = y - H z.
//! Both systems use partial pivoting. We never form the inverse of A0.
use super::{budget, Dense, Device, System};
use anyhow::{ensure, Result};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;

pub struct Rows {
    ids: Vec<u32>,
    ptr: Vec<u32>,
    col: Vec<u32>,
    positions: Vec<usize>,
}

impl Rows {
    pub fn new(s: &System, positions: Vec<usize>) -> Self {
        let mut columns = vec![0; s.k.len()];
        for j in 0..s.graph.ncols() {
            columns[s.graph.col_range(j)].fill(j as u32);
        }
        let mut positions = positions;
        positions.sort_unstable_by_key(|&p| (s.graph.row_idx()[p], columns[p]));
        let mut ids = vec![];
        let mut ptr = vec![];
        let mut col = vec![];
        for &p in &positions {
            let i = s.graph.row_idx()[p] as u32;
            if ids.last() != Some(&i) {
                ids.push(i);
                ptr.push(col.len() as u32);
            }
            col.push(columns[p]);
        }
        ptr.push(col.len() as u32);
        Self {
            ids,
            ptr,
            col,
            positions,
        }
    }

    pub fn eligible(&self, n: usize) -> bool {
        !self.ids.is_empty() && self.ids.len() * 2 < n
    }
}

pub(super) struct Update {
    n: u32,
    rank: u32,
    positions: Vec<usize>,
    base: Vec<f64>,
    delta: Vec<f64>,
    ids: CudaSlice<u32>,
    ptr: CudaSlice<u32>,
    col: CudaSlice<u32>,
    values: CudaSlice<f64>,
    influence: CudaSlice<f64>,
    rhs: CudaSlice<f64>,
    reduced: Dense,
    select: CudaFunction,
    project: CudaFunction,
    recover: CudaFunction,
    pub step: Option<f64>,
    pub active: bool,
    initialized: bool,
}

impl Update {
    pub fn new(
        device: &mut Device,
        module: &Arc<CudaModule>,
        rows: &Rows,
        n: usize,
    ) -> Result<Self> {
        let rank = rows.ids.len();
        let entries = rows.positions.len();
        let reduced = Dense::new(device, rank)?;
        let s = device.handle.stream();
        let graph_bytes = 4 * (rank + rows.ptr.len() + entries);
        let bytes = graph_bytes + 8 * (entries + n * rank + rank);
        budget(bytes, s.context().mem_get_info()?.0)?;
        device.stats.allocated_bytes += bytes;
        device.stats.host_to_device_bytes += graph_bytes as u64;
        device.stats.update_rows = rank;
        device.stats.update_entries = entries;
        Ok(Self {
            n: n as u32,
            rank: rank as u32,
            positions: rows.positions.clone(),
            base: vec![0.; entries],
            delta: vec![0.; entries],
            ids: s.clone_htod(&rows.ids)?,
            ptr: s.clone_htod(&rows.ptr)?,
            col: s.clone_htod(&rows.col)?,
            values: s.alloc_zeros(entries)?,
            influence: s.alloc_zeros(n * rank)?,
            rhs: s.alloc_zeros(rank)?,
            reduced,
            select: module.load_function("frame_select")?,
            project: module.load_function("frame_project")?,
            recover: module.load_function("frame_recover")?,
            step: None,
            active: false,
            initialized: false,
        })
    }

    pub fn anchor(&mut self, values: &[f64], h: f64) {
        self.step = Some(h);
        self.active = false;
        self.initialized = false;
        for (v, &p) in self.base.iter_mut().zip(&self.positions) {
            *v = values[p];
        }
    }

    pub fn factor(&mut self, d: &mut Device, full: &Dense, values: &[f64]) -> Result<i32> {
        self.active = false;
        for ((v, &base), &p) in self.delta.iter_mut().zip(&self.base).zip(&self.positions) {
            *v = values[p] - base;
            self.active |= *v != 0.;
        }
        if !self.active {
            return Ok(0);
        }
        if !self.initialized {
            let s = d.handle.stream();
            s.memset_zeros(&mut self.influence)?;
            let mut call = s.launch_builder(&self.select);
            call.arg(&self.n)
                .arg(&self.rank)
                .arg(&self.ids)
                .arg(&mut self.influence);
            // One distinct unit vector per selected equation.
            unsafe {
                call.launch(LaunchConfig::for_num_elems(self.rank))?;
            }
            d.solve(full, &mut self.influence, 0)?;
            ensure!(
                d.status("getrs", 1)? == 0,
                "cuSOLVER influence solve failed"
            );
            d.stats.influence_solves += 1;
            self.initialized = true;
        }
        let s = d.handle.stream();
        s.memcpy_htod(&self.delta, &mut self.values)?;
        d.stats.host_to_device_bytes += (8 * self.delta.len()) as u64;
        let mut call = s.launch_builder(&self.project);
        call.arg(&self.n)
            .arg(&self.rank)
            .arg(&1u32)
            .arg(&self.ptr)
            .arg(&self.col)
            .arg(&self.values)
            .arg(&self.influence)
            .arg(&mut self.reduced.matrix);
        // CSR columns index the n rows of H. Write rank^2 column-major entries.
        unsafe {
            call.launch(LaunchConfig::for_num_elems(self.rank * self.rank))?;
        }
        d.stats.reduced_factorizations += 1;
        d.factor(&mut self.reduced)
    }

    pub fn correct(&mut self, d: &mut Device, y: &mut CudaSlice<f64>) -> Result<()> {
        let mut call = d.handle.stream().launch_builder(&self.project);
        call.arg(&self.n)
            .arg(&self.rank)
            .arg(&0u32)
            .arg(&self.ptr)
            .arg(&self.col)
            .arg(&self.values)
            .arg(&*y)
            .arg(&mut self.rhs);
        // One column of length n on input and length rank on output.
        unsafe {
            call.launch(LaunchConfig::for_num_elems(self.rank))?;
        }
        d.solve(&self.reduced, &mut self.rhs, 1)?;
        d.stats.reduced_solves += 1;
        let mut call = d.handle.stream().launch_builder(&self.recover);
        call.arg(&self.n)
            .arg(&self.rank)
            .arg(&self.influence)
            .arg(&self.rhs)
            .arg(y);
        // H is n by rank. Each lane owns a distinct output equation.
        unsafe {
            call.launch(LaunchConfig::for_num_elems(self.n))?;
        }
        Ok(())
    }
}
