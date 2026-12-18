//! Sparse triangular solves for the symmetric elastic effective matrix.
//! Only the diagonal blocks of the *triangular factor* are inverted. All
//! couplings between blocks are retained, including fill after reordering.
use super::{budget, Device, System};
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, LaunchConfig, PushKernelArg};
use faer::{
    dyn_stack::{MemBuffer, MemStack},
    sparse::{
        linalg::{
            cholesky::{
                factorize_symbolic_cholesky, CholeskySymbolicParams, SymbolicCholeskyRaw,
                SymmetricOrdering,
            },
            SupernodalThreshold,
        },
        SparseColMatRef,
    },
    Par, Side,
};
use std::sync::{Arc, Mutex};

// Keep the wide, branching end of the tree shallow to control inverse
// fill. Deeper bands along the tail reduce dependent kernel launches.
const FIRST_DEPTH: usize = 32;
const TAIL_DEPTH: usize = 192;
const SMALL_DEPTH: usize = 128;
const TILE: u32 = 4;
const MAX_ENTRIES: usize = 16_000_000;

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
    // Forward substitution consumes rhs and writes scratch. Backward
    // substitution consumes scratch and writes rhs. A coupling operates
    // in the opposite direction, updating the current load in place.
    fn reads_rhs(self) -> bool {
        self.forward != self.coupling
    }
}

struct Cached {
    elastic: Vec<f64>,
    plan: Arc<Plan>,
}

/// One gravity plan and one dynamic plan per multi-record model. Never
/// share device allocations or nonlinear state. Compare every coefficient
/// because damping and the integration step can differ between records.
#[derive(Default)]
pub struct Plans([Mutex<Option<Cached>>; 2]);

impl Plans {
    fn get(&self, system: &System, elastic: &[f64], h: f64) -> Result<(Arc<Plan>, bool)> {
        let mut slot = self.0[usize::from(h != 0.)]
            .lock()
            .map_err(|_| anyhow::anyhow!("sparse plan cache poisoned"))?;
        if let Some(entry) = &*slot {
            if elastic == entry.elastic {
                return Ok((entry.plan.clone(), true));
            }
            // Cutbacks and alternative damping do not displace the main
            // plan or block other workers while their plan is constructed.
            drop(slot);
            return Ok((Arc::new(Plan::new(system, elastic)?), false));
        }
        let plan = Arc::new(Plan::new(system, elastic)?);
        *slot = Some(Cached {
            elastic: elastic.to_vec(),
            plan: plan.clone(),
        });
        Ok((plan, false))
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
        Self::build(s, elastic, SupernodalThreshold::AUTO)
    }

    fn build(s: &System, elastic: &[f64], threshold: SupernodalThreshold) -> Result<Self> {
        let n = s.graph.ncols();
        let a = SparseColMatRef::new(s.graph.as_ref(), elastic);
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
        let band = |depth: usize| {
            if compact {
                depth / SMALL_DEPTH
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
        let mut lower = vec![Vec::new(); n];
        let mut upper = vec![Vec::new(); n];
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

pub(super) struct Blocks {
    rows_single: CudaFunction,
    coupling: CudaFunction,
    rows_many: CudaFunction,
    coupling_many: CudaFunction,
    n: u32,
    target: CudaSlice<u32>,
    ptr: CudaSlice<u32>,
    col: CudaSlice<u32>,
    val: CudaSlice<f64>,
    scratch: CudaSlice<f64>,
    stages: Vec<Stage>,
    pub bytes: usize,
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
        let (plan, hit) = match system.plans.get() {
            Some(cache) => cache.get(system, elastic, h)?,
            None => (Arc::new(Plan::new(system, elastic)?), false),
        };
        d.stats.plan_cache_hits += u64::from(hit);
        let n = system.graph.ncols();
        let upload = 4 * (plan.target.len() + plan.ptr.len()) + 12 * plan.val.len();
        let bytes = upload + 8 * n * rank.max(1);
        let s = d.handle.stream();
        budget(bytes, s.context().mem_get_info()?.0)?;
        d.stats.host_to_device_bytes += upload as u64;
        d.stats.allocated_bytes += bytes;
        d.stats.block_groups = plan.bands;
        d.stats.block_stages = plan.stages.len();
        d.stats.block_entries = plan.val.len();
        d.stats.sparse_anchors += 1;
        Ok(Self {
            rows_single: module.load_function("frame_rows")?,
            coupling: module.load_function("frame_coupling")?,
            rows_many: module.load_function("frame_rows_many")?,
            coupling_many: module.load_function("frame_coupling_many")?,
            n: n as u32,
            target: s.clone_htod(&plan.target)?,
            ptr: s.clone_htod(&plan.ptr)?,
            col: s.clone_htod(&plan.col)?,
            val: s.clone_htod(&plan.val)?,
            scratch: s.alloc_zeros(n * rank.max(1))?,
            stages: plan.stages.clone(),
            bytes,
        })
    }

    pub fn solve(&mut self, rhs: &mut CudaSlice<f64>) -> Result<()> {
        let n = self.n;
        let cols = rhs.len() as u32 / n;
        ensure!(
            cols > 0 && rhs.len() == (n * cols) as usize && rhs.len() <= self.scratch.len(),
            "invalid blocked RHS"
        );
        for stage in &self.stages {
            let kernel = match (cols > 1, stage.coupling) {
                (true, true) => &self.coupling_many,
                (true, false) => &self.rows_many,
                (false, true) => &self.coupling,
                (false, false) => &self.rows_single,
            };
            let mut call = self.ptr.stream().launch_builder(kernel);
            call.arg(&n)
                .arg(&stage.start)
                .arg(&stage.rows)
                .arg(&cols)
                .arg(&self.target)
                .arg(&self.ptr)
                .arg(&self.col)
                .arg(&self.val);
            if stage.reads_rhs() {
                call.arg(&*rhs).arg(&mut self.scratch);
            } else {
                call.arg(&self.scratch).arg(&mut *rhs);
            }
            // Each warp owns one physical output row in up to TILE
            // columns. Stages are ordered on one stream. Coupling rows
            // read solved groups and mutate only their own pending load.
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (stage.rows.div_ceil(4), cols.div_ceil(TILE), 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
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
            let plan = Plan::build(&s, &s.k, strategy).unwrap();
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
        let mut invalid = stream.alloc_zeros::<f64>(n + 1).unwrap();
        assert!(blocks.solve(&mut invalid).is_err());
        let mut oversized = stream.alloc_zeros::<f64>(n * 34).unwrap();
        assert!(blocks.solve(&mut oversized).is_err());
    }
}
