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

impl Plan {
    fn new(s: &System, elastic: &[f64]) -> Result<Self> {
        let n = s.graph.ncols();
        let a = SparseColMatRef::new(s.graph.as_ref(), elastic);
        let symbolic = factorize_symbolic_cholesky(
            s.graph.as_ref(),
            Side::Lower,
            SymmetricOrdering::Amd,
            CholeskySymbolicParams {
                supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SIMPLICIAL,
                ..Default::default()
            },
        )?;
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
        let SymbolicCholeskyRaw::Simplicial(factor) = symbolic.raw() else {
            anyhow::bail!("expected simplicial Cholesky");
        };
        let perm = symbolic
            .perm()
            .context("missing AMD permutation")?
            .arrays()
            .0;
        let ptr = factor.col_ptr();
        let idx = factor.row_idx();
        let mut level = vec![0; n];
        for j in 0..n {
            ensure!(
                idx[ptr[j]] == j && l[ptr[j]].is_normal(),
                "invalid Cholesky diagonal"
            );
            for &i in &idx[ptr[j] + 1..ptr[j + 1]] {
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
        for group in &groups {
            for (start, &j) in group.iter().enumerate() {
                for p in ptr[j] + 1..ptr[j + 1] {
                    let i = idx[p];
                    if level[i] != level[j] {
                        lower[i].push((j, -l[p]));
                        upper[j].push((i, -l[p]));
                        entries += 2;
                    }
                }
                // Forward substitution on a unit vector restricted to this
                // diagonal block. Preserve every nonzero, without dropping
                // small coefficients or building a dense n by n matrix.
                x[j] = 1.;
                for &k in &group[start..] {
                    if x[k] == 0. {
                        continue;
                    }
                    let v = x[k] / l[ptr[k]];
                    x[k] = 0.;
                    ensure!(v.is_finite(), "nonfinite inverse block entry");
                    inverse[k].push((j, v));
                    transpose[j].push((k, v));
                    entries += 2;
                    for p in ptr[k] + 1..ptr[k + 1] {
                        let i = idx[p];
                        if level[i] == level[k] {
                            x[i] -= l[p] * v;
                        }
                    }
                }
                ensure!(
                    entries <= MAX_ENTRIES,
                    "sparse block storage exceeds budget"
                );
            }
        }
        let mut plan = Plan {
            ptr: vec![0],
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
