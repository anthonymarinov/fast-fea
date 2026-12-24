//! Optional, suite-wide admission estimate. This is not a device reservation.
//! The allocator and per-allocation free-space checks still decide at runtime.
use super::{blocks::MAX_ENTRIES, context, CudaBlas, CudaContext, DnHandle, MAX_EQUATIONS};
use crate::structure::condensed::{batch_columns, MAX_SPARSE_EQUATIONS};
use crate::structure::{history::LinearSolver, Case, Model, Suite};
use anyhow::{ensure, Result};
use serde::Serialize;
use std::sync::Arc;

const MIB: u64 = 1 << 20;

#[derive(Serialize)]
pub struct Admission {
    requested_workers: usize,
    pub workers: usize,
    budget_bytes: u64,
    free_after_context_bytes: u64,
    usable_bytes: u64,
    handle_probe_bytes: u64,
    shared_bytes: u64,
    per_worker_bytes: u64,
    estimated_bytes: u64,
    // Retain the primary context across the probe and the worker launches.
    #[serde(skip)]
    _context: Arc<CudaContext>,
}

struct Storage {
    shared: u64,
    private: u64,
}

impl Storage {
    fn estimate(model: &Model, suite: &Suite) -> Result<Self> {
        let s = &model.system;
        let n = s.graph.ncols() as u64;
        let mut sparse = false;
        let mut condensed = false;
        let mut uniform = true;
        let mut first = None;
        for case in &suite.cases {
            let Case::History { input, .. } = case else {
                anyhow::bail!("expected CUDA history");
            };
            match input.linear_solver {
                Some(LinearSolver::CudaSparse) => {
                    sparse = true;
                    uniform &= input.same_fixed_operator(first.get_or_insert(input));
                }
                Some(LinearSolver::CudaCondensed) => condensed = true,
                Some(LinearSolver::CudaDense) => (),
                _ => anyhow::bail!("expected CUDA solver"),
            }
        }
        // Keep arithmetic within the supported solver dimensions. Invalid
        // records in unbudgeted suites still fail individually as usual.
        ensure!(
            n <= MAX_SPARSE_EQUATIONS as u64,
            "CUDA memory planning limited to {MAX_SPARSE_EQUATIONS} equations"
        );
        let (r, entries) = if condensed || (sparse && model.effects.active()) {
            let rows = model.effects.update_rows(s);
            rows.check_storage(n as usize)?;
            (rows.ids.len() as u64, rows.positions.len() as u64)
        } else {
            (0, 0)
        };
        let columns = 8 * n * r;
        // RHS and info. Update graph, coefficients, active indices and two
        // vectors. Allow two work arrays during reduced workspace growth.
        let mut private = 8 * n + 4;
        if r > 0 {
            private += 12 * entries + 32 * r + 4 + 24 * r * r;
        }
        if condensed {
            private += columns;
        }
        // Reserve room for the pivoted dense fallback at supported orders,
        // including its scatter map, values, pivots and a square work array.
        if n <= MAX_EQUATIONS as u64 {
            private += 12 * s.k.len() as u64 + 4 * n + 16 * n * n;
        }
        let mut shared = 0;
        if sparse {
            // Each direction stores at most one triangle. At most four
            // target/offset pairs per equation. Allow one bounded scratch
            // batch per builder, even if the columns are never needed.
            let fill = (n * (n + 1)).min(MAX_ENTRIES as u64);
            let scratch = 8 * n * batch_columns(n as usize, r as usize) as u64;
            let anchor = 12 * fill + 32 * n + 4 + columns + scratch;
            private += 8 * n + super::equilibrium::storage(model) as u64;
            if suite.cases.len() > 1 {
                // At most one shared static and one shared dynamic operator.
                shared = 2 * anchor;
            }
            if !uniform || suite.cases.len() == 1 {
                // Different grids, damping or cutbacks may each need a
                // private operator while both shared slots remain occupied.
                private += anchor;
            }
        }
        Ok(Self { shared, private })
    }

    fn limit(&self, requested: usize, available: u64) -> Result<usize> {
        let capacity = available.saturating_sub(self.shared) / self.private;
        ensure!(
            capacity > 0,
            "CUDA memory budget cannot admit one worker: estimated {} MiB above context, {} MiB usable",
            (self.shared + self.private).div_ceil(MIB),
            available / MIB
        );
        Ok(requested.min(capacity as usize))
    }
}

impl Admission {
    pub fn plan(model: &Model, suite: &Suite, requested: usize, mib: u32) -> Result<Self> {
        let mut storage = Storage::estimate(model, suite)?;
        let budget = u64::from(mib) * MIB;
        // Allow for module loading, stream state, allocator granularity and
        // small work arrays. Reject impossible requests before probing.
        storage.private += 16 * MIB;
        storage.limit(requested, budget)?;
        let ctx = context()?;
        let before = ctx.mem_get_info()?.0 as u64;
        // Never interpret another process releasing memory during the
        // probe as a free handle. Include the solver's first-stream buffer
        // and at least our two compact pools in the planning allowance.
        let floor = if ctx.compute_capability()?.0 >= 9 {
            40
        } else {
            12
        } * MIB;
        storage.private += floor;
        storage.limit(requested, budget.min(before.saturating_sub(64 * MIB)))?;
        // Libraries, GPU generation and inherited workspace settings can
        // all change the cost of a worker. Sample one pair ahead of Rayon.
        let during = {
            let stream = ctx.new_stream()?;
            let _solver = DnHandle::new(stream.clone())?;
            let _blas = CudaBlas::new(stream.clone())?;
            stream.synchronize()?;
            ctx.mem_get_info()?.0 as u64
        };
        let free = before.min(ctx.mem_get_info()?.0 as u64);
        let usable = budget.min(free.saturating_sub(64 * MIB));
        let measured = free.saturating_sub(during);
        storage.private += measured.saturating_sub(floor);
        let workers = storage.limit(requested, usable)?;
        Ok(Self {
            requested_workers: requested,
            workers,
            budget_bytes: budget,
            free_after_context_bytes: free,
            usable_bytes: usable,
            handle_probe_bytes: measured,
            shared_bytes: storage.shared,
            per_worker_bytes: storage.private,
            estimated_bytes: storage.shared + storage.private * workers as u64,
            _context: ctx,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_charges_shared_storage_once_and_never_rounds_up() {
        let s = Storage {
            shared: 17,
            private: 31,
        };
        for bytes in [0, 17, 47] {
            assert!(s.limit(8, bytes).is_err());
        }
        assert_eq!(s.limit(8, 48).unwrap(), 1);
        assert_eq!(s.limit(8, 109).unwrap(), 2);
        assert_eq!(s.limit(8, 110).unwrap(), 3);
        assert_eq!(s.limit(2, u64::MAX).unwrap(), 2);
    }

    fn storage(inputs: &[(&str, f64, u32)]) -> Storage {
        use crate::structure::Input;
        let model = serde_json::from_str::<Input>(include_str!(
            "../../../benchmarks/seismic/s1-nonlinear.json"
        ))
        .unwrap()
        .compile()
        .unwrap();
        let cases: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(id, &(solver, dt, cutbacks))| {
                serde_json::json!({"id": id.to_string(), "kind":"history",
                "input":{"dt_s":dt, "ground_xy_m_s2":[[0.,0.],[1.,0.]],"watch":[],
                         "linear_solver":solver, "max_cutbacks":cutbacks}})
            })
            .collect();
        let mut suite: Suite =
            serde_json::from_value(serde_json::json!({"version":1,"cases":cases})).unwrap();
        for case in &mut suite.cases {
            let Case::History { input, .. } = case else {
                unreachable!()
            };
            input.use_cuda(&model).unwrap();
        }
        Storage::estimate(&model, &suite).unwrap()
    }

    #[test]
    fn only_fixed_matching_sparse_steps_can_omit_private_operators() {
        let pulse = ("sparse", 0.02, 0);
        let pair = storage(&[pulse; 2]);
        let multiple = storage(&[pulse; 6]);
        let single = storage(&[pulse]);
        assert!(pair.shared > 0);
        assert_eq!(pair.shared, multiple.shared);
        assert_eq!(pair.private, multiple.private);
        assert_eq!(single.shared, 0);
        assert_eq!(single.private, pair.private + pair.shared / 2);
        for other in [("sparse", 0.01, 0), ("sparse", 0.02, 1)] {
            let changed = storage(&[pulse, other]);
            assert_eq!(changed.private, single.private);
            assert_eq!(changed.shared, pair.shared);
        }
        let dense = storage(&[("dense", 0.02, 0)]);
        let condensed = storage(&[("condensed", 0.02, 0)]);
        let mixed = storage(&[pulse, ("condensed", 0.02, 0)]);
        assert_eq!(dense.shared + condensed.shared, 0);
        assert!(dense.private < condensed.private && condensed.private < mixed.private);
        assert_eq!(mixed.shared, pair.shared);
    }
}
