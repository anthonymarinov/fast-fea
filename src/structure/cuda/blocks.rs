//! Sparse triangular solves for the symmetric elastic effective matrix.
//! Only the diagonal blocks of the *triangular factor* are inverted. All
//! couplings between blocks are retained, including fill after reordering.
mod graph;
use super::{budget, Device, Stats, System};
use crate::structure::condensed::batch_columns;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
use faer::{
    dyn_stack::{MemBuffer, MemStack},
    sparse::{
        linalg::{
            cholesky::{
                factorize_symbolic_cholesky, CholeskySymbolicParams, SymbolicCholesky,
                SymbolicCholeskyRaw, SymmetricOrdering,
            },
            SupernodalThreshold,
        },
        SparseColMatRef,
    },
    Par, Side,
};
use graph::CorrectionGraph;
use std::sync::{Arc, Mutex};
use std::time::Instant;

// Keep the wide, branching end of the tree shallow to control inverse
// fill. Deeper bands along the tail reduce dependent kernel launches.
const FIRST_DEPTH: usize = 32;
const TAIL_DEPTH: usize = 192;
const SMALL_DEPTH: usize = 128;
const TILE: u32 = 4;
pub(super) const MAX_ENTRIES: usize = 16_000_000;

#[derive(Default)]
struct Plan {
    target: Vec<u32>,
    ptr: Vec<u32>,
    col: Vec<u32>,
    val: Vec<f64>,
    bands: usize,
    stages: Vec<Stage>,
}

#[derive(Clone, Copy)]
struct Stage {
    start: u32,
    rows: u32,
    coupling: bool,
    forward: bool,
}

impl Stage {
    fn config(self, cols: u32) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (self.rows.div_ceil(4), cols.div_ceil(TILE), 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    // Forward substitution consumes rhs and writes scratch. Backward
    // substitution consumes scratch and writes rhs. A coupling operates
    // in the opposite direction, updating the current load in place.
    fn reads_rhs(self) -> bool {
        self.forward != self.coupling
    }
}

struct Cached {
    elastic: Vec<f64>,
    operator: Arc<Operator>,
}

#[derive(Default)]
enum Slot {
    #[default]
    Idle,
    Prepared(Vec<f64>, Plan),
    Claimed,
    Resident(Cached),
}

/// Cache only immutable data for one compiled model. Gravity and the first
/// dynamic matrix have separate slots. Other step sizes and damping values
/// may use private operators without evicting either shared one.
#[derive(Default)]
pub struct Plans {
    slots: [Mutex<Slot>; 2],
    common_gravity: bool,
}

impl Plans {
    pub fn for_suite(common_gravity: bool) -> Self {
        Self {
            common_gravity,
            ..Self::default()
        }
    }

    /// A worker waiting for another record's gravity solve can build one
    /// CPU plan concurrently with device initialization. Prefer the dynamic
    /// plan because its entire build can overlap gravity even on two workers.
    /// Never wait for another helper, and never publish speculative errors.
    pub fn prepare(&self, s: &System, dynamic: impl FnOnce() -> Vec<f64>) {
        if !self.common_gravity {
            return;
        }
        for i in [1, 0] {
            let Ok(mut slot) = self.slots[i].try_lock() else {
                continue;
            };
            if !matches!(*slot, Slot::Idle) {
                continue;
            }
            *slot = Slot::Claimed;
            let elastic = if i == 0 { s.k.clone() } else { dynamic() };
            if elastic.iter().all(|v| v.is_finite()) {
                if let Ok(plan) = Plan::new(s, &elastic) {
                    *slot = Slot::Prepared(elastic, plan);
                }
            }
            return;
        }
    }

    fn get(
        &self,
        d: &mut Device,
        system: &System,
        elastic: &[f64],
        h: f64,
    ) -> Result<Arc<Operator>> {
        let start = Instant::now();
        let mut slot = self.slots[usize::from(h != 0.)]
            .lock()
            .map_err(|_| anyhow::anyhow!("sparse plan cache poisoned"))?;
        d.stats.setup.cache_wait_s += start.elapsed().as_secs_f64();
        if let Slot::Resident(entry) = &*slot {
            if elastic == entry.elastic
                && d.handle.stream().context() == entry.operator.ptr.stream().context()
            {
                d.stats.plan_cache_hits += 1;
                return Ok(entry.operator.clone());
            }
            drop(slot);
            return Operator::upload(d, system, elastic, false, None);
        }
        let prepared = match std::mem::replace(&mut *slot, Slot::Claimed) {
            Slot::Prepared(key, plan) if elastic == key => Some(plan),
            _ => None,
        };
        if h == 0. && self.common_gravity {
            drop(slot);
            return Operator::upload(d, system, elastic, false, prepared);
        }
        let operator = Operator::upload(d, system, elastic, true, prepared)?;
        *slot = Slot::Resident(Cached {
            elastic: elastic.to_vec(),
            operator: operator.clone(),
        });
        Ok(operator)
    }
}

/// Values start at the diagonal. Rows omitted from the index slice
/// form a consecutive prefix within the supernode (just the diagonal
/// in the simplicial layout).
struct Column<'a> {
    values: &'a [f64],
    rows: &'a [usize],
}

impl Column<'_> {
    fn below(&self, j: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let end = j + self.values.len() - self.rows.len();
        (j + 1..end)
            .chain(self.rows.iter().copied())
            .zip(self.values[1..].iter().copied())
    }
}

impl Plan {
    fn new(s: &System, elastic: &[f64]) -> Result<Self> {
        // Static, dynamic and off-grid anchors share this exact sparsity
        // pattern. The no-relaxation layout here differs from the CPU LLT.
        let symbolic = s
            .block_symbolic
            .get_or_init(|| Self::analyze(s, SupernodalThreshold::AUTO))
            .as_ref()
            .map_err(|&e| e)?;
        Self::build(s, elastic, symbolic)
    }

    fn analyze(
        s: &System,
        threshold: SupernodalThreshold,
    ) -> Result<SymbolicCholesky<usize>, faer::sparse::FaerError> {
        // Dense panels speed up wide fronts. Keep the exact symbolic
        // pattern (no relaxed supernodes) for the elimination tree below.
        let analyze = |threshold| {
            factorize_symbolic_cholesky(
                s.graph.as_ref(),
                Side::Lower,
                SymmetricOrdering::Amd,
                CholeskySymbolicParams {
                    supernodal_flop_ratio_threshold: threshold,
                    supernodal_params: faer::sparse::linalg::SymbolicSupernodalParams {
                        relax: None,
                    },
                    ..Default::default()
                },
            )
        };
        let mut symbolic = analyze(threshold)?;
        if symbolic.len_val() > MAX_ENTRIES / 2
            && matches!(symbolic.raw(), SymbolicCholeskyRaw::Supernodal(_))
        {
            // Panel padding must not exclude a previously admissible frame.
            symbolic = analyze(SupernodalThreshold::FORCE_SIMPLICIAL)?;
        }
        Ok(symbolic)
    }

    fn build(s: &System, elastic: &[f64], symbolic: &SymbolicCholesky<usize>) -> Result<Self> {
        let n = s.graph.ncols();
        let a = SparseColMatRef::new(s.graph.as_ref(), elastic);
        ensure!(
            symbolic.len_val() <= MAX_ENTRIES / 2,
            "sparse anchor fill exceeds budget"
        );
        let mut l = vec![0.; symbolic.len_val()];
        let mut mem = MemBuffer::try_new(
            symbolic.factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default()),
        )?;
        symbolic
            .factorize_numeric_llt(
                &mut l,
                a,
                Side::Lower,
                Default::default(),
                Par::Seq,
                MemStack::new(&mut mem),
                Default::default(),
            )
            .context("elastic anchor is not positive definite")?;
        let mut columns = Vec::with_capacity(n);
        match symbolic.raw() {
            SymbolicCholeskyRaw::Simplicial(factor) => {
                let ptr = factor.col_ptr();
                for j in 0..n {
                    ensure!(factor.row_idx()[ptr[j]] == j, "invalid Cholesky column");
                    columns.push(Column {
                        values: &l[ptr[j]..ptr[j + 1]],
                        rows: &factor.row_idx()[ptr[j] + 1..ptr[j + 1]],
                    });
                }
            }
            SymbolicCholeskyRaw::Supernodal(factor) => {
                let ll =
                    faer::sparse::linalg::cholesky::supernodal::SupernodalLltRef::new(factor, &l);
                for node in 0..factor.n_supernodes() {
                    let block = ll.supernode(node);
                    let panel = block
                        .val()
                        .try_as_col_major()
                        .context("noncontiguous Cholesky panel")?;
                    for j in 0..panel.ncols() {
                        columns.push(Column {
                            values: &panel.col(j).as_slice()[j..],
                            rows: block.pattern(),
                        });
                    }
                }
            }
        }
        ensure!(columns.len() == n, "incomplete Cholesky factor");
        let perm = symbolic
            .perm()
            .context("missing AMD permutation")?
            .arrays()
            .0;
        Self::from_columns(&columns, perm)
    }

    fn from_columns(columns: &[Column<'_>], perm: &[usize]) -> Result<Self> {
        let n = columns.len();
        let mut level = vec![0; n];
        for (j, column) in columns.iter().enumerate() {
            ensure!(column.values[0].is_normal(), "invalid Cholesky diagonal");
            for (i, _) in column.below(j) {
                level[i] = level[i].max(level[j] + 1);
            }
        }
        let height = level.iter().max().unwrap() + 1;
        // A column has at most one inverse entry per level on its
        // ancestor path. Retain the old partition near the storage cap.
        let fill: usize = columns.iter().map(|c| c.values.len()).sum();
        let compact = height <= SMALL_DEPTH || fill + n * TAIL_DEPTH > MAX_ENTRIES / 2;
        // Bound additional inverse entries even if every ancestor
        // becomes nonzero. One level needs only the original diagonal.
        ensure!(fill <= MAX_ENTRIES / 2, "sparse anchor fill exceeds budget");
        let small_depth = ((MAX_ENTRIES / 2 - fill) / n + 1).min(SMALL_DEPTH);
        let band = |depth: usize| {
            if compact {
                depth / small_depth
            } else {
                depth.saturating_sub(FIRST_DEPTH - 1).div_ceil(TAIL_DEPTH)
            }
        };
        let mut groups = vec![vec![]; band(height - 1) + 1];
        for (j, value) in level.iter_mut().enumerate() {
            *value = band(*value);
            groups[*value].push(j);
        }

        // For each group g, apply b_g -= L_g,<g y_<g followed by
        // y_g = inv(L_gg) b_g. Repeat in reverse order with the transposes.
        // Count both ends before scattering the off-band entries. A long
        // coupling row can otherwise reallocate many times as columns arrive.
        let mut incoming = vec![0usize; n];
        let mut outgoing = vec![0usize; n];
        for (j, c) in columns.iter().enumerate() {
            for (i, v) in c.below(j) {
                if level[i] != level[j] && v != 0. {
                    incoming[i] += 1;
                    outgoing[j] += 1;
                }
            }
        }
        let mut lower: Vec<_> = incoming.into_iter().map(Vec::with_capacity).collect();
        let mut upper: Vec<_> = outgoing.into_iter().map(Vec::with_capacity).collect();
        let mut inverse = vec![Vec::new(); n];
        let mut transpose = vec![Vec::new(); n];
        let mut x = vec![0.; n];
        let mut entries = 0;
        // A unit load in column j can reach only its ancestors in
        // the elimination tree. Levels strictly increase on that path,
        // so a path leaving the current band cannot come back. Select
        // parents from the symbolic pattern even for numerical zeros.
        let mut within = vec![Vec::new(); n];
        let mut parent = vec![n; n];
        for j in 0..n {
            for (i, value) in columns[j].below(j) {
                if level[i] == level[j] {
                    parent[j] = parent[j].min(i);
                    if value != 0. {
                        within[j].push((i, value));
                    }
                } else if value != 0. {
                    lower[i].push((j, -value));
                    upper[j].push((i, -value));
                    entries += 2;
                }
            }
        }
        // Repeated substitution now visits only local edges on the path.
        // The first band can contain thousands of unrelated branches.
        for j in 0..n {
            x[j] = 1.;
            let mut k = j;
            while k < n {
                if x[k] != 0. {
                    let v = x[k] / columns[k].values[0];
                    x[k] = 0.;
                    ensure!(v.is_finite(), "nonfinite inverse block entry");
                    inverse[k].push((j, v));
                    transpose[j].push((k, v));
                    entries += 2;
                    for &(i, a) in &within[k] {
                        x[i] -= a * v;
                    }
                }
                k = parent[k];
            }
            ensure!(
                entries <= MAX_ENTRIES,
                "sparse block storage exceeds budget"
            );
        }
        drop(within);
        let mut plan = Plan {
            ptr: vec![0],
            bands: groups.len(),
            col: Vec::with_capacity(entries),
            val: Vec::with_capacity(entries),
            ..Default::default()
        };
        for (forward, external, local) in [(true, lower, inverse), (false, upper, transpose)] {
            for count in 0..groups.len() {
                let group = &groups[if forward {
                    count
                } else {
                    groups.len() - 1 - count
                }];
                // A load without external couplings is already in place.
                // Omit its identity row and skip fully empty stages.
                for (coupling, rows) in [(true, &external), (false, &local)] {
                    let start = plan.target.len() as u32;
                    for &i in group {
                        if coupling && rows[i].is_empty() {
                            continue;
                        }
                        plan.target.push(perm[i] as u32);
                        for &(j, v) in &rows[i] {
                            plan.col.push(perm[j] as u32);
                            plan.val.push(v);
                        }
                        plan.ptr.push(plan.col.len() as u32);
                    }
                    let rows = plan.target.len() as u32 - start;
                    if rows != 0 {
                        plan.stages.push(Stage {
                            start,
                            rows,
                            forward,
                            coupling,
                        });
                    }
                }
            }
        }
        debug_assert_eq!(plan.val.len(), entries);
        Ok(plan)
    }
}

struct Influence {
    ids: Vec<u32>,
    columns: Arc<CudaSlice<f64>>,
}

struct Operator {
    target: CudaSlice<u32>,
    ptr: CudaSlice<u32>,
    col: CudaSlice<u32>,
    val: CudaSlice<f64>,
    bands: usize,
    stages: Vec<Stage>,
    bytes: usize,
    // Only shared operators retain H. Single records and off-grid anchors
    // release it with the worker's current update.
    influence: Option<Mutex<Option<Influence>>>,
}

impl Operator {
    fn upload(
        d: &mut Device,
        system: &System,
        elastic: &[f64],
        shared: bool,
        prepared: Option<Plan>,
    ) -> Result<Arc<Self>> {
        let plan = if let Some(plan) = prepared {
            d.stats.setup.prepared_plans += 1;
            plan
        } else {
            let start = Instant::now();
            let plan = Plan::new(system, elastic)?;
            d.stats.setup.plan_build_s += start.elapsed().as_secs_f64();
            plan
        };
        let start = Instant::now();
        let bytes = 4 * (plan.target.len() + plan.ptr.len()) + 12 * plan.val.len();
        let s = d.handle.stream();
        budget(bytes, s.context().mem_get_info()?.0)?;
        let operator = Arc::new(Self {
            target: s.clone_htod(&plan.target)?,
            ptr: s.clone_htod(&plan.ptr)?,
            col: s.clone_htod(&plan.col)?,
            val: s.clone_htod(&plan.val)?,
            bands: plan.bands,
            stages: plan.stages,
            bytes,
            influence: shared.then(Mutex::default),
        });
        if shared {
            // Publish only completed allocations and uploads. No subsequent
            // stream can write the arrays, including on a failed analysis.
            s.synchronize()?;
            d.stats.cache_bytes_added += bytes;
        }
        d.stats.setup.block_upload_s += start.elapsed().as_secs_f64();
        d.stats.block_upload_bytes += bytes as u64;
        d.stats.host_to_device_bytes += bytes as u64;
        Ok(operator)
    }
}

pub(super) struct Blocks {
    graph: Option<CorrectionGraph>,
    use_graph: bool,
    pending: Vec<f64>,
    rows_single: CudaFunction,
    coupling: CudaFunction,
    rows_many: CudaFunction,
    coupling_many: CudaFunction,
    n: u32,
    max_cols: usize,
    operator: Arc<Operator>,
    scratch: CudaSlice<f64>,
    pub bytes: usize,
}

impl Drop for Blocks {
    fn drop(&mut self) {
        if self.operator.influence.is_some() || self.graph.is_some() {
            // Finish every read of the shared operator and H before releasing
            // this lease. This also covers early returns after a kernel launch.
            // The allocations can be freed on a different worker's stream.
            let s = self.scratch.stream();
            s.context().record_err(s.synchronize());
        }
    }
}

impl Blocks {
    pub fn new(
        d: &mut Device,
        module: &Arc<CudaModule>,
        system: &System,
        elastic: &[f64],
        h: f64,
        rank: usize,
    ) -> Result<Self> {
        ensure!(
            elastic.len() == system.k.len() && elastic.iter().all(|v| v.is_finite()),
            "invalid elastic anchor"
        );
        let operator = match system.plans.get() {
            Some(cache) => cache.get(d, system, elastic, h)?,
            None => Operator::upload(d, system, elastic, false, None)?,
        };
        let n = system.graph.ncols();
        let s = d.handle.stream();
        budget(8 * n, s.context().mem_get_info()?.0)?;
        let mut bytes = 8 * n;
        if operator.influence.is_none() {
            bytes += operator.bytes;
        }
        d.stats.allocated_bytes += bytes;
        d.stats.block_groups = operator.bands;
        d.stats.block_stages = operator.stages.len();
        d.stats.block_entries = operator.val.len();
        d.stats.sparse_anchors += 1;
        Ok(Self {
            graph: None,
            pending: Vec::new(),
            use_graph: h != 0. && operator.stages.len() > 2,
            rows_single: module.load_function("frame_rows")?,
            coupling: module.load_function("frame_coupling")?,
            rows_many: module.load_function("frame_rows_many")?,
            coupling_many: module.load_function("frame_coupling_many")?,
            n: n as u32,
            max_cols: rank.max(1),
            operator,
            scratch: s.alloc_zeros(n)?,
            bytes,
        })
    }

    /// H depends only on the elastic operator and the ordered indices of
    /// the unit loads. It does not depend on the active rows at this step.
    pub fn influence(
        &mut self,
        d: &mut Device,
        ids: &[u32],
        initialize: impl FnOnce(&mut CudaSlice<f64>) -> Result<()>,
    ) -> Result<Arc<CudaSlice<f64>>> {
        let start = Instant::now();
        let operator = self.operator.clone();
        let mut slot = operator
            .influence
            .as_ref()
            .map(|cache| cache.lock())
            .transpose()
            .map_err(|_| anyhow::anyhow!("influence cache poisoned"))?;
        d.stats.setup.cache_wait_s += start.elapsed().as_secs_f64();
        if let Some(Some(entry)) = slot.as_deref() {
            if ids == entry.ids {
                d.stats.influence_cache_hits += 1;
                return Ok(entry.columns.clone());
            }
            // An alternate row selection cannot displace the primary set.
            slot = None;
        }
        let start = Instant::now();
        let count = self.n as usize * ids.len();
        let bytes = 8 * count;
        let s = d.handle.stream();
        let scratch = if ids.len() > 1 {
            8 * self.n as usize * batch_columns(self.n as usize, ids.len())
        } else {
            0
        };
        budget(bytes + scratch, s.context().mem_get_info()?.0)?;
        let mut columns = s.alloc_zeros(count)?;
        initialize(&mut columns)?;
        self.solve(&mut columns)?;
        let columns = Arc::new(columns);
        if let Some(mut slot) = slot {
            s.synchronize()?;
            *slot = Some(Influence {
                ids: ids.to_vec(),
                columns: columns.clone(),
            });
            d.stats.cache_bytes_added += bytes;
        } else {
            self.bytes += bytes;
            d.stats.allocated_bytes += bytes;
        }
        d.stats.setup.influence_build_s += start.elapsed().as_secs_f64();
        d.stats.influence_solves += 1;
        Ok(columns)
    }

    /// At fixed h, A0 does not change when the reduced tangent changes.
    /// Submit A0^-1 b before assembly. The subsequent factorization may
    /// use the scratch vector on this stream, but never the correction RHS.
    pub fn start(
        &mut self,
        rhs: &[f64],
        resident: Option<&CudaSlice<f64>>,
        buffer: &mut CudaSlice<f64>,
        stats: &mut Stats,
    ) -> Result<()> {
        if self.use_graph {
            self.pending.clear();
            self.enqueue(rhs, resident, buffer, stats)?;
            self.pending.extend_from_slice(rhs);
        }
        Ok(())
    }

    pub fn apply(
        &mut self,
        rhs: &[f64],
        buffer: &mut CudaSlice<f64>,
        stats: &mut Stats,
    ) -> Result<()> {
        // A result can be consumed only once, by the same operator, buffer
        // and bit-identical load. Dropping the anchor discards pending work.
        if !self.pending.is_empty() {
            let matches = self.pending.len() == rhs.len()
                && self
                    .pending
                    .iter()
                    .zip(rhs)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            self.pending.clear();
            if matches {
                self.check_buffer(buffer)?;
                stats.early_solves += 1;
                return Ok(());
            }
        }
        self.enqueue(rhs, None, buffer, stats)
    }

    fn check_buffer(&self, buffer: &CudaSlice<f64>) -> Result<()> {
        let stream = self.scratch.stream();
        ensure!(
            buffer.len() == self.n as usize && Arc::ptr_eq(buffer.stream(), stream),
            "invalid CUDA correction buffer"
        );
        if let Some(graph) = &self.graph {
            ensure!(
                buffer.device_ptr(stream).0 == graph.rhs,
                "CUDA correction buffer changed"
            );
        }
        Ok(())
    }

    /// Only the persistent correction vector is eligible. Influence columns
    /// (even a single column) have their own storage and use direct launches.
    fn enqueue(
        &mut self,
        rhs: &[f64],
        resident: Option<&CudaSlice<f64>>,
        buffer: &mut CudaSlice<f64>,
        stats: &mut Stats,
    ) -> Result<()> {
        self.check_buffer(buffer)?;
        ensure!(
            rhs.len() == buffer.len() && crate::structure::linear::finite(rhs),
            "invalid CUDA right-hand side"
        );
        let stream = self.scratch.stream().clone();
        if let Some(rows) = resident {
            ensure!(
                rows.len() == 2 * rhs.len() && Arc::ptr_eq(&stream, rows.stream()),
                "invalid resident residual"
            );
            stream.memcpy_dtod(&rows.slice(..rhs.len()), buffer)?;
            stats.resident_loads += 1;
        } else {
            stream.memcpy_htod(rhs, buffer)?;
            stats.host_to_device_bytes += std::mem::size_of_val(rhs) as u64;
        }
        if self.use_graph && self.graph.is_none() {
            self.graph = Some(CorrectionGraph::new(self, buffer)?);
            stats.graph_builds += 1;
        }
        if let Some(graph) = &self.graph {
            graph.launch()?;
            stats.graph_launches += 1;
        } else {
            self.solve(buffer)?;
        }
        stats.triangular_solves += 2;
        Ok(())
    }

    fn solve(&mut self, rhs: &mut CudaSlice<f64>) -> Result<()> {
        let n = self.n as usize;
        let cols = rhs.len() / n;
        ensure!(
            cols > 0 && rhs.len() == n * cols && cols <= self.max_cols,
            "invalid blocked RHS"
        );
        self.solve_batches(rhs, batch_columns(n, cols))
    }

    fn solve_batches(&mut self, rhs: &mut CudaSlice<f64>, width: usize) -> Result<()> {
        let n = self.n;
        let stride = n as usize * width;
        // The same stream consumes each whole batch before reusing scratch.
        // A one-column last batch may use the ordinary vector kernels.
        let mut batch;
        let scratch = if width > 1 {
            batch = self.scratch.stream().alloc_zeros(stride)?;
            &mut batch
        } else {
            &mut self.scratch
        };
        for start in (0..rhs.len()).step_by(stride) {
            let end = (start + stride).min(rhs.len());
            let cols = ((end - start) / n as usize) as u32;
            let operator = &self.operator;
            let stream = scratch.stream().clone();
            for stage in &operator.stages {
                let kernel = match (cols > 1, stage.coupling) {
                    (true, true) => &self.coupling_many,
                    (true, false) => &self.rows_many,
                    (false, true) => &self.coupling,
                    (false, false) => &self.rows_single,
                };
                // Always launch on the consuming worker's stream. The operator
                // may have been uploaded on another worker's stream.
                let mut call = stream.launch_builder(kernel);
                call.arg(&n)
                    .arg(&stage.start)
                    .arg(&stage.rows)
                    .arg(&cols)
                    .arg(&operator.target)
                    .arg(&operator.ptr)
                    .arg(&operator.col)
                    .arg(&operator.val);
                let load;
                let mut result;
                if stage.reads_rhs() {
                    load = rhs.slice(start..end);
                    call.arg(&load).arg(&mut *scratch);
                } else {
                    result = rhs.slice_mut(start..end);
                    call.arg(&*scratch).arg(&mut result);
                }
                // Each warp owns one physical output row in up to TILE
                // columns. Coupling rows read solved groups and mutate only
                // their own pending load.
                unsafe {
                    call.launch(stage.config(cols))?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::linear::Assembly;

    // Join chains to a dense hub. Some branches have symbolic connections
    // which vanish numerically, others connect across several block bands.
    // Leave one independent row to exercise a disconnected tree.
    fn branched_system() -> System {
        let n = 802;
        let mut assembly = Assembly::default();
        let dof = |i| vec![(i, 1.)];
        for j in 0..n {
            assembly.add(&dof(j), &dof(j), 1. + (j % 7) as f64, 0.);
        }
        for j in 0..n - 1 {
            let mut connect = |i| {
                let line = vec![(j, 1.), (i, -1.)];
                assembly.add(&line, &line, 4., 0.);
            };
            if j < 640 {
                connect(j + 1);
                if j % 17 == 0 {
                    assembly.reserve(&dof(j + 7), &dof(j));
                    assembly.reserve(&dof(j), &dof(j + 7));
                }
            } else {
                for i in j + 1..n - 1 {
                    connect(i);
                }
            }
        }
        assembly.finish(&vec![String::new(); n]).unwrap()
    }

    #[test]
    fn both_cholesky_layouts_recover_a_branched_frame() {
        let s = branched_system();
        let n = s.graph.ncols();
        let expected: Vec<_> = (0..n).map(|i| ((17 * i % 41) as f64 - 20.) / 7.).collect();
        let load = s.multiply(&s.k, &expected);
        for strategy in [
            SupernodalThreshold::FORCE_SIMPLICIAL,
            SupernodalThreshold::FORCE_SUPERNODAL,
        ] {
            let symbolic = Plan::analyze(&s, strategy).unwrap();
            let plan = Plan::build(&s, &s.k, &symbolic).unwrap();
            assert!(plan.bands > 1);
            assert!(plan.stages.len() <= 4 * plan.bands - 2);
            // Replay the packed operators with serial dot products to
            // isolate errors in symbolic indexing from device reductions.
            let mut rhs = load.clone();
            let mut scratch = vec![f64::NAN; n];
            for stage in &plan.stages {
                let (x, y) = if stage.reads_rhs() {
                    (&rhs, &mut scratch)
                } else {
                    (&scratch, &mut rhs)
                };
                for r in stage.start..stage.start + stage.rows {
                    let i = r as usize;
                    let dst = plan.target[i] as usize;
                    let range = plan.ptr[i] as usize..plan.ptr[i + 1] as usize;
                    let seed = if stage.coupling { y[dst] } else { 0. };
                    y[dst] = range.fold(seed, |a, p| a + plan.val[p] * x[plan.col[p] as usize]);
                }
            }
            let x = s.check_solution(&s.k, &load, rhs, None).unwrap();
            assert!(x.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }

    #[test]
    fn shared_analysis_survives_failed_and_changed_numeric_anchors() {
        let s = branched_system();
        let mut bad = s.k.clone();
        bad[0] = -1.;
        assert!(Plan::new(&s, &bad).is_err());
        let original = Plan::new(&s, &s.k).unwrap();
        let mut changed = s.k.clone();
        changed[0] *= 2.;
        let updated = Plan::new(&s, &changed).unwrap();
        let independent = Plan::analyze(&s, SupernodalThreshold::AUTO).unwrap();
        let fresh = Plan::build(&s, &changed, &independent).unwrap();
        assert_ne!(original.val, updated.val);
        assert_eq!(updated.target, fresh.target);
        assert_eq!(updated.ptr, fresh.ptr);
        assert_eq!(updated.col, fresh.col);
        assert_eq!(updated.val, fresh.val);
        assert_eq!(Plan::new(&s, &s.k).unwrap().val, original.val);
    }

    #[test]
    fn prepared_operators_are_rechecked_before_use() {
        for same in [true, false] {
            let s = branched_system();
            let plans = s.plans.get_or_init(|| Plans::for_suite(true));
            // The waiting record can have a different dynamic step size.
            // Reject even a one-ULP discrepancy in its predicted operator.
            plans.prepare(&s, || {
                let mut base = s.k.clone();
                if !same {
                    base[0] = base[0].next_up();
                }
                base
            });
            plans.prepare(&s, || panic!("gravity uses the static matrix"));
            let mut lu = super::super::Lu::new(&s, None, true).unwrap();
            let rhs = vec![1.; s.graph.ncols()];
            for h in [0., 0.02] {
                lu.factor(&s, &s.k, h, Some(&s.k)).unwrap();
                lu.checked_solve(&s, &s.k, &rhs, None).unwrap();
            }
            assert!(lu.stats().full_retry.is_none());
            assert_eq!(lu.stats().setup.prepared_plans, 1 + u32::from(same));
            assert_eq!(lu.stats().plan_cache_hits, 0);
        }
    }

    #[test]
    fn correction_replay_is_bound_to_the_worker_load_and_anchor() {
        use super::super::{Anchor, Lu, Rows};
        let s = branched_system();
        let n = s.graph.ncols();
        let rows = Rows::new(&s, vec![0]);
        let mut lu = Lu::new(&s, Some(&rows), true).unwrap();
        let rhs: Vec<_> = (0..n).map(|i| (i % 17) as f64 - 8.).collect();
        lu.factor(&s, &s.k, 0.02, Some(&s.k)).unwrap();
        let stream = lu.device.handle.stream().clone();
        let mut temporary = stream.clone_htod(&rhs).unwrap();
        let Anchor::Sparse(blocks) = &mut lu.anchor else {
            unreachable!()
        };
        blocks.solve(&mut temporary).unwrap();
        let direct = stream.clone_dtoh(&temporary).unwrap();
        assert_eq!(lu.checked_solve(&s, &s.k, &rhs, None).unwrap(), direct);
        let Anchor::Sparse(blocks) = &mut lu.anchor else {
            unreachable!()
        };
        assert!(blocks
            .apply(&rhs, &mut temporary, &mut lu.device.stats)
            .is_err());

        // A single influence column uses the same scratch vector but must
        // not replay into the pending correction's destination.
        let mut tangent = s.k.clone();
        tangent[0] += 2.;
        lu.start_correction(&rhs).unwrap();
        lu.factor(&s, &tangent, 0.02, None).unwrap();
        let x = lu.checked_solve(&s, &tangent, &rhs, None).unwrap();
        let oracle = s
            .solve(&s.factor(&tangent).unwrap(), &tangent, &rhs)
            .unwrap();
        assert!(x.iter().zip(oracle).all(|(a, b)| (a - b).abs() < 1e-12));
        assert_eq!(lu.stats().influence_solves, 1);
        assert_eq!(lu.stats().graph_launches, 2);

        // A changed load must run again. Consuming a result twice would
        // apply the reduced correction to the previously corrected vector.
        lu.start_correction(&vec![1.; n]).unwrap();
        assert_eq!(lu.checked_solve(&s, &tangent, &rhs, None).unwrap(), x);
        assert_eq!(lu.checked_solve(&s, &tangent, &rhs, None).unwrap(), x);
        assert_eq!(lu.stats().graph_launches, 5);
        assert_eq!(lu.stats().early_solves, 1);
        assert!(lu.start_correction(&rhs[..n - 1]).is_err());
        assert!(lu.start_correction(&vec![f64::NAN; n]).is_err());

        // Abandon queued work on cutback, even if the next load is identical.
        lu.start_correction(&rhs).unwrap();
        let base: Vec<_> = s.k.iter().map(|v| v * 2.).collect();
        lu.factor(&s, &base, 0.01, Some(&base)).unwrap();
        let x = lu.checked_solve(&s, &base, &rhs, None).unwrap();
        assert!(x
            .iter()
            .zip(direct)
            .all(|(a, b)| (2. * a - b).abs() < 1e-12));
        assert_eq!(lu.stats().graph_builds, 2);
        assert_eq!(lu.stats().early_solves, 1);
        assert!(lu.stats().full_retry.is_none());
        lu.start_correction(&rhs).unwrap();
        assert!(lu.restart(true, true));
        assert!(lu.solve(&rhs).is_err());
        assert_eq!(lu.stats().graph_launches, 0);
    }

    #[test]
    fn failed_reduced_pivot_retires_a_queued_graph_before_dense_retry() {
        use super::super::{Anchor, Lu, Rows};
        let s = branched_system();
        // The last row is isolated, with an exactly representable inverse.
        let last = s.k.len() - 1;
        assert_eq!(s.k[last], 4.);
        let rows = Rows::new(&s, vec![last]);
        let mut lu = Lu::new(&s, Some(&rows), true).unwrap();
        let rhs = vec![1.; s.graph.ncols()];
        lu.factor(&s, &s.k, 0.02, Some(&s.k)).unwrap();
        lu.start_correction(&rhs).unwrap();
        let mut tangent = s.k.clone();
        tangent[last] = 0.;
        assert!(lu.factor(&s, &tangent, 0.02, None).is_err());
        assert!(lu.stats().full_retry.as_deref().unwrap().contains("pivot"));
        assert!(matches!(lu.anchor, Anchor::Pivoted(_)));
        tangent[last] = 2.;
        lu.factor(&s, &tangent, 0.01, Some(&s.k)).unwrap();
        let x = lu.checked_solve(&s, &tangent, &rhs, None).unwrap();
        assert_eq!(x.last(), Some(&0.5));
        assert_eq!(lu.stats().graph_launches, 1);
        assert_eq!(lu.stats().early_solves, 0);
    }

    #[test]
    fn column_tiles_match_single_solves_and_fresh_sparse_lu() {
        let s = branched_system();
        let mut lu = super::super::Lu::new(&s, None, true).unwrap();
        let mut blocks = Blocks::new(&mut lu.device, &lu.module, &s, &s.k, 0., 33).unwrap();
        let stream = lu.device.handle.stream();
        let n = s.graph.ncols();
        let oracle = s.factor(&s.k).unwrap();
        let mut loads = Vec::new();
        let mut single = Vec::new();
        for j in 0..33 {
            let mut b = vec![0.; n];
            if j % 2 == 0 {
                b[(j * 53) % n] = 1.;
            } else {
                for (i, v) in b.iter_mut().enumerate() {
                    *v = ((i * 19 + j * 5) % 17) as f64 - 8.;
                }
            }
            let mut rhs = stream.clone_htod(&b).unwrap();
            blocks.solve(&mut rhs).unwrap();
            let x = stream.clone_dtoh(&rhs).unwrap();
            let expected = s.solve(&oracle, &s.k, &b).unwrap();
            assert!(x.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-12));
            single.extend(x);
            loads.extend(b);
        }
        // Exercise full tiles, all partial widths, and workspace reuse
        // after shrinking the batch. No stale scratch entry may contribute.
        for cols in [2, 3, 4, 5, 7, 8, 31, 32, 33, 1, 5] {
            let mut rhs = stream.clone_htod(&loads[..n * cols]).unwrap();
            blocks.solve(&mut rhs).unwrap();
            let got = stream.clone_dtoh(&rhs).unwrap();
            assert_eq!(got, single[..n * cols]);
        }
        for width in [1, 4, 7, 8, 16] {
            let mut rhs = stream.clone_htod(&loads).unwrap();
            blocks.solve_batches(&mut rhs, width).unwrap();
            assert_eq!(stream.clone_dtoh(&rhs).unwrap(), single);
        }
        let mut invalid = stream.alloc_zeros::<f64>(n + 1).unwrap();
        assert!(blocks.solve(&mut invalid).is_err());
        let mut oversized = stream.alloc_zeros::<f64>(n * 34).unwrap();
        assert!(blocks.solve(&mut oversized).is_err());
    }
}
