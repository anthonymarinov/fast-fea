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

const DEPTH: usize = 128;
const MAX_ENTRIES: usize = 16_000_000;

#[derive(Default)]
struct Plan {
    target: Vec<u32>,
    ptr: Vec<u32>,
    col: Vec<u32>,
    val: Vec<f64>,
    groups: Vec<(u32, u32)>,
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
        let mut groups = vec![vec![]; level.iter().max().unwrap() / DEPTH + 1];
        for (j, value) in level.iter_mut().enumerate() {
            *value /= DEPTH;
            groups[*value].push(j);
        }

        // For each group g, apply b_g -= L_g,<g y_<g followed by
        // y_g = inv(L_gg) b_g. Repeat in reverse order with the transposes.
        let mut lower = vec![Vec::new(); n];
        let mut upper = vec![Vec::new(); n];
        let mut inverse = vec![Vec::new(); n];
        let mut transpose = vec![Vec::new(); n];
        let mut x = vec![0.; n];
        let mut entries = 2 * n;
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
                } else {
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
                // Both stages use the physical equation order at the device
                // boundary. Every output row belongs to exactly one warp.
                for (subtract, rows) in [(true, &external), (false, &local)] {
                    plan.groups
                        .push((plan.target.len() as u32, group.len() as u32));
                    for &i in group {
                        plan.target.push(perm[i] as u32);
                        if subtract {
                            plan.col.push(perm[i] as u32);
                            plan.val.push(1.);
                        }
                        for &(j, v) in &rows[i] {
                            plan.col.push(perm[j] as u32);
                            plan.val.push(v);
                        }
                        plan.ptr.push(plan.col.len() as u32);
                    }
                }
            }
        }
        debug_assert_eq!(plan.val.len(), entries);
        Ok(plan)
    }
}

pub(super) struct Blocks {
    kernel: CudaFunction,
    n: u32,
    target: CudaSlice<u32>,
    ptr: CudaSlice<u32>,
    col: CudaSlice<u32>,
    val: CudaSlice<f64>,
    scratch: CudaSlice<f64>,
    groups: Vec<(u32, u32)>,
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
        d.stats.block_groups = plan.groups.len() / 4;
        d.stats.block_entries = plan.val.len();
        d.stats.sparse_anchors += 1;
        Ok(Self {
            kernel: module.load_function("frame_rows")?,
            n: n as u32,
            target: s.clone_htod(&plan.target)?,
            ptr: s.clone_htod(&plan.ptr)?,
            col: s.clone_htod(&plan.col)?,
            val: s.clone_htod(&plan.val)?,
            scratch: s.alloc_zeros(n * rank.max(1))?,
            groups: plan.groups.clone(),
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
        for (k, &(start, rows)) in self.groups.iter().enumerate() {
            let mut call = self.ptr.stream().launch_builder(&self.kernel);
            call.arg(&n)
                .arg(&start)
                .arg(&rows)
                .arg(&self.target)
                .arg(&self.ptr)
                .arg(&self.col)
                .arg(&self.val);
            if k % 2 == 0 {
                call.arg(&*rhs).arg(&mut self.scratch);
            } else {
                call.arg(&self.scratch).arg(&mut *rhs);
            }
            // One warp per row and grid Y per column. The stream orders
            // groups, so the next stage can only read completed results.
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (rows.div_ceil(4), cols, 1),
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
            assert!(plan.groups.len() > 4);
            // Replay the packed operators with serial dot products to
            // isolate errors in symbolic indexing from device reductions.
            let mut rhs = load.clone();
            let mut scratch = vec![f64::NAN; n];
            for (k, &(start, rows)) in plan.groups.iter().enumerate() {
                let (x, y) = if k % 2 == 0 {
                    (&rhs, &mut scratch)
                } else {
                    (&scratch, &mut rhs)
                };
                for r in start..start + rows {
                    let i = r as usize;
                    let dst = plan.target[i] as usize;
                    let range = plan.ptr[i] as usize..plan.ptr[i + 1] as usize;
                    y[dst] = range.map(|p| plan.val[p] * x[plan.col[p] as usize]).sum();
                }
            }
            let x = s.check_solution(&s.k, &load, rhs, None).unwrap();
            assert!(x.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }
}
