//! A matched CPU implementation of the row update used by CUDA. The anchor
//! uses pivoted LU of the first tangent or Cholesky of the elastic operator.
//! The reduced update can be nonsymmetric and always uses pivoted LU.
use super::linear::{Factor, System};
use anyhow::{ensure, Result};
use faer::{
    linalg::solvers::{PartialPivLu, Solve},
    Col, Mat,
};

// Bound persistent H independently from temporary batched solves. These
// sizes also keep all column-major element offsets in the CUDA u32 range.
pub(super) const MAX_SPARSE_EQUATIONS: usize = 131_072;
const MAX_INFLUENCE: usize = 1 << 27; // 1 GiB of doubles per anchor
const BATCH_ENTRIES: usize = 1 << 23; // 64 MiB of right-hand sides

pub(super) fn batch_columns(n: usize, rank: usize) -> usize {
    rank.min((BATCH_ENTRIES / n).max(1))
}

#[derive(Clone)]
pub struct Rows {
    pub ids: Vec<u32>,
    pub ptr: Vec<u32>,
    pub col: Vec<u32>,
    pub positions: Vec<usize>,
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

    /// Restrict the update to rows with at least one exact change. An
    /// unchanged row of I + B H is an identity row and its RHS is zero,
    /// hence its solution component is zero even for nonsymmetric B.
    /// Row numbers index the fixed support and influence columns.
    pub fn differences(
        &self,
        base: &[f64],
        values: &[f64],
        delta: &mut [f64],
        active: &mut Vec<u32>,
    ) {
        active.clear();
        for (i, pair) in self.ptr.windows(2).enumerate() {
            let mut changed = false;
            for p in pair[0] as usize..pair[1] as usize {
                delta[p] = values[self.positions[p]] - base[p];
                changed |= delta[p] != 0.;
            }
            if changed {
                active.push(i as u32);
            }
        }
    }

    pub fn check_storage(&self, n: usize) -> Result<()> {
        ensure!(
            n <= MAX_SPARSE_EQUATIONS && self.ids.len() <= 4096 && n.saturating_mul(self.ids.len()) <= MAX_INFLUENCE,
            "condensation limited to {MAX_SPARSE_EQUATIONS} equations, 4096 changing rows and {MAX_INFLUENCE} influence entries"
        );
        Ok(())
    }

    pub fn eligible(&self, n: usize) -> bool {
        !self.ids.is_empty() && self.ids.len() * 2 < n
    }
}

/// One rank-one material change per disjoint pair of relative rotations.
/// The indices refer to columns of the existing unit-load influence matrix.
#[derive(Clone, Copy)]
pub(super) struct Hinge {
    pub ends: [u32; 2],
    pub change: f64,
}

pub struct Condensed {
    hinges: Vec<Hinge>,
    full: Factor,
    base: Vec<f64>,
    delta: Vec<f64>,
    influence: Option<Mat<f64>>,
    reduced: Option<PartialPivLu<f64>>,
    active: Vec<u32>,
}

impl Rows {
    fn project(&self, delta: &[f64], x: &[f64], i: usize) -> f64 {
        let range = self.ptr[i] as usize..self.ptr[i + 1] as usize;
        self.col[range.clone()]
            .iter()
            .zip(&delta[range])
            .map(|(&k, v)| x[k as usize] * v)
            .sum()
    }
}

impl Condensed {
    pub fn new(s: &System, rows: &Rows, values: &[f64]) -> Result<Self> {
        Ok(Self::from_anchor(s.factor(values)?, rows, values))
    }

    #[cfg(test)]
    pub fn elastic(s: &System, rows: &Rows, base: &[f64], values: &[f64]) -> Result<Self> {
        let mut op = Self::elastic_anchor(s, rows, base)?;
        op.update(s, rows, values)?;
        Ok(op)
    }

    pub fn elastic_anchor(s: &System, rows: &Rows, base: &[f64]) -> Result<Self> {
        Ok(Self::from_anchor(s.elastic_factor(base)?, rows, base))
    }

    fn from_anchor(full: Factor, rows: &Rows, values: &[f64]) -> Self {
        Self {
            hinges: vec![],
            full,
            base: rows.positions.iter().map(|&p| values[p]).collect(),
            delta: vec![0.; rows.positions.len()],
            influence: None,
            reduced: None,
            active: Vec::with_capacity(rows.ids.len()),
        }
    }

    pub fn update(&mut self, s: &System, rows: &Rows, values: &[f64]) -> Result<()> {
        ensure!(super::linear::finite(values), "nonfinite tangent");
        self.reduced = None;
        self.hinges.clear();
        rows.differences(&self.base, values, &mut self.delta, &mut self.active);
        if self.active.is_empty() {
            return Ok(());
        }
        self.initialize(s, rows);
        let h = self.influence.as_ref().unwrap();
        let rank = self.active.len();
        // Share the traversal of a sparse row across four independent
        // columns without changing the order of products within each dot.
        let mut matrix = Mat::<f64>::zeros(rank, rank);
        for j in (0..rank).step_by(4) {
            let columns: [&[f64]; 4] = std::array::from_fn(|k| {
                h.col_as_slice(self.active[(j + k).min(rank - 1)] as usize)
            });
            for (i, &row) in self.active.iter().enumerate() {
                let row = row as usize;
                let mut sums = [0.; 4];
                for p in rows.ptr[row] as usize..rows.ptr[row + 1] as usize {
                    let v = self.delta[p];
                    let col = rows.col[p] as usize;
                    for k in 0..4 {
                        sums[k] += columns[k][col] * v;
                    }
                }
                for k in 0..(rank - j).min(4) {
                    matrix[(i, j + k)] = f64::from(i == j + k) + sums[k];
                }
            }
        }
        self.factor(matrix)
    }

    fn initialize(&mut self, s: &System, rows: &Rows) {
        self.influence.get_or_insert_with(|| {
            let mut h = Mat::zeros(s.graph.ncols(), rows.ids.len());
            for (j, &i) in rows.ids.iter().enumerate() {
                h[(i as usize, j)] = 1.;
            }
            self.full.apply_columns(&mut h);
            h
        });
    }

    // For q_i = e_a - e_b the material update is Q D Q^T. Use differences
    // of existing influence columns, so full Newton needs no second cache.
    pub(super) fn update_hinges(
        &mut self,
        s: &System,
        rows: &Rows,
        values: &[f64],
        hinges: &[Hinge],
    ) -> Result<()> {
        ensure!(super::linear::finite(values), "nonfinite tangent");
        self.reduced = None;
        self.active.clear();
        self.hinges.clear();
        self.hinges.extend_from_slice(hinges);
        if hinges.is_empty() {
            return Ok(());
        }
        self.initialize(s, rows);
        let h = self.influence.as_ref().unwrap();
        let matrix = Mat::from_fn(hinges.len(), hinges.len(), |i, j| {
            let [a, b] = hinges[i].ends.map(|k| rows.ids[k as usize] as usize);
            let [c, d] = hinges[j].ends.map(|k| k as usize);
            let jump = (h[(a, c)] - h[(b, c)]) - (h[(a, d)] - h[(b, d)]);
            f64::from(i == j) + hinges[i].change * jump
        });
        self.factor(matrix)
    }

    fn factor(&mut self, matrix: Mat<f64>) -> Result<()> {
        let rank = matrix.ncols();
        let lu = matrix.partial_piv_lu();
        ensure!(
            (0..rank).all(|i| lu.U()[(i, i)].is_normal()),
            "singular condensed factor"
        );
        self.reduced = Some(lu);
        Ok(())
    }

    pub fn apply(&self, rows: &Rows, rhs: &[f64]) -> Vec<f64> {
        let mut y = self.full.apply(rhs);
        if let Some(reduced) = &self.reduced {
            let h = self.influence.as_ref().unwrap();
            if !self.hinges.is_empty() {
                let z = reduced.solve(Col::from_fn(self.hinges.len(), |i| {
                    let [a, b] = self.hinges[i].ends.map(|k| rows.ids[k as usize] as usize);
                    self.hinges[i].change * (y[a] - y[b])
                }));
                for (j, hinge) in self.hinges.iter().enumerate() {
                    let [a, b] = hinge.ends.map(|k| h.col_as_slice(k as usize));
                    let v = z[j];
                    for ((value, &left), &right) in y.iter_mut().zip(a).zip(b) {
                        *value -= (left - right) * v;
                    }
                }
                return y;
            }
            let z = reduced.solve(Col::from_fn(self.active.len(), |i| {
                rows.project(&self.delta, &y, self.active[i] as usize)
            }));
            for (j, &column) in self.active.iter().enumerate() {
                let v = z[j];
                for (value, &a) in y.iter_mut().zip(h.col_as_slice(column as usize)) {
                    *value -= a * v;
                }
            }
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::linear::Assembly;

    #[test]
    fn large_influence_and_batch_storage_are_bounded_separately() {
        let mut rows = Rows {
            ids: vec![0; 1024],
            ptr: vec![],
            col: vec![],
            positions: vec![],
        };
        let n = MAX_SPARSE_EQUATIONS;
        assert!(rows.check_storage(n).is_ok());
        assert!(rows.check_storage(n + 1).is_err());
        assert_eq!(batch_columns(n, 1024), 64);
        assert_eq!(batch_columns(n, 63), 63);
        rows.ids.push(0);
        assert!(rows.check_storage(n).is_err());
        rows.ids.resize(4097, 0);
        assert!(rows.check_storage(10000).is_err());
    }

    #[test]
    fn elastic_anchor_applies_the_first_tangent_and_rejects_singular_updates() {
        let mut a = Assembly::default();
        for i in 0..5 {
            a.add(&vec![(i, 1.)], &vec![(i, 1.)], 1., 0.);
        }
        a.reserve(&vec![(0, 1.)], &vec![(1, 1.)]);
        let s = a.finish(&vec![String::new(); 5]).unwrap();
        let rows = Rows::new(&s, vec![0, 1]);
        let mut values = s.k.clone();
        values[0] = -1.;
        values[1] = 2.;
        let mut lu = Condensed::elastic(&s, &rows, &s.k, &values).unwrap();
        let b = [1., 3., 0., 5., 7.];
        let oracle = s.solve(&s.factor(&values).unwrap(), &values, &b).unwrap();
        assert_eq!(lu.apply(&rows, &b), oracle);
        values[0] = 0.;
        assert!(lu.update(&s, &rows, &values).is_err());
        assert!(Condensed::elastic(&s, &rows, &s.k, &values).is_err());
        let mut bad = s.k.clone();
        bad[0] = -1.;
        assert!(Condensed::elastic(&s, &rows, &bad, &s.k).is_err());
    }

    #[test]
    fn single_ulp_changes_are_retained_and_zero_rows_are_removed() {
        let mut a = Assembly::default();
        for i in 0..4 {
            a.add(&vec![(i, 1.)], &vec![(i, 1.)], 1., 0.);
        }
        let s = a.finish(&vec![String::new(); 4]).unwrap();
        let rows = Rows::new(&s, (0..4).collect());
        let mut active = vec![0, 1, 2, 3];
        let mut delta = [0.; 4];
        let values = [1., 1. + f64::EPSILON, 1., -3.];
        rows.differences(&s.k, &values, &mut delta, &mut active);
        assert_eq!(active, [1, 3]);
        assert_eq!(delta, [0., f64::EPSILON, 0., -4.]);
        rows.differences(&s.k, &s.k, &mut delta, &mut active);
        assert!(active.is_empty());
        assert_eq!(delta, [0.; 4]);
    }

    // The rows alternate between scattered subsets, including different
    // memberships of equal size. Include CUDA warp and LU size boundaries.
    fn changing_support(gpu: bool) {
        const R: usize = 257;
        const N: usize = 2 * R + 3;
        let mut a = Assembly::default();
        for i in 0..N {
            let row = vec![(i, 1.)];
            a.add(&row, &row, 4., 0.);
            if i > 0 {
                let prev = vec![(i - 1, 1.)];
                a.add(&row, &prev, -0.5, 0.);
                a.add(&prev, &row, -0.5, 0.);
            }
        }
        let s = a.finish(&vec![String::new(); N]).unwrap();
        let rows = Rows::new(
            &s,
            (0..s.k.len())
                .filter(|&p| s.graph.row_idx()[p] % 2 == 1 && s.graph.row_idx()[p] < 2 * R)
                .collect(),
        );
        assert_eq!(rows.ids.len(), R);
        let mut cpu = Condensed::new(&s, &rows, &s.k).unwrap();
        let mut elastic = Condensed::elastic(&s, &rows, &s.k, &s.k).unwrap();
        #[cfg(feature = "cuda")]
        let mut device =
            gpu.then(|| crate::structure::cuda::Lu::new(&s, Some(&rows), true).unwrap());
        let expected: Vec<_> = (0..N).map(|i| ((11 * i % 19) as f64 - 8.) / 3.).collect();
        for (step, count) in [
            0, 1, 31, 32, 33, 33, 65, 64, 63, 127, 128, 129, 131, 255, 256, R, 0, 1,
        ]
        .into_iter()
        .enumerate()
        {
            let mut values = s.k.clone();
            for j in 0..count {
                let row = (37 * j + 13 * step) % R;
                let start = rows.ptr[row] as usize;
                values[rows.positions[start]] += 0.125;
                values[rows.positions[start + 1]] -= 0.75;
            }
            let b = s.multiply(&values, &expected);
            let oracle = s.solve(&s.factor(&values).unwrap(), &values, &b).unwrap();
            for cpu in [&mut cpu, &mut elastic] {
                cpu.update(&s, &rows, &values).unwrap();
                assert_eq!(cpu.active.len(), count);
                let x = s
                    .check_solution(&values, &b, cpu.apply(&rows, &b), None)
                    .unwrap();
                assert!(x.iter().zip(&oracle).all(|(x, y)| (x - y).abs() < 1e-12));
            }
            #[cfg(feature = "cuda")]
            if let Some(lu) = &mut device {
                lu.factor(&s, &values, 1., (step == 0).then_some(s.k.as_slice()))
                    .unwrap();
                let x = lu.checked_solve(&s, &values, &b, None).unwrap();
                assert!(x.iter().zip(&oracle).all(|(x, y)| (x - y).abs() < 1e-12));
                assert!(lu.stats().full_retry.is_none());
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(lu) = device {
            let stats = lu.stats();
            // Only the 257-row update requires GETRS and its status.
            assert_eq!(stats.reduced_triangular_pairs + 1, stats.reduced_solves);
            assert_eq!(stats.status_reads, stats.factorizations + 1);
        }
        #[cfg(not(feature = "cuda"))]
        assert!(!gpu);
    }

    #[test]
    fn compact_updates_match_fresh_sparse_lu() {
        changing_support(cfg!(feature = "cuda"));
    }
    #[test]
    fn hinge_pairs_match_sparse_lu_and_switch_back_to_general_rows() {
        // Nonlocal influence through a tridiagonal anchor. A signed change
        // may grow, shrink, vanish or cross the triangular-solve boundary.
        let n = 526;
        let mut assembly = Assembly::default();
        for i in 0..n {
            let r = vec![(i, 1.)];
            assembly.add(&r, &r, 4., 0.);
            if i > 0 {
                let edge = vec![(i, 1.), (i - 1, -1.)];
                assembly.add(&edge, &edge, 0.25, 0.);
            }
        }
        let s = assembly.finish(&vec![String::new(); n]).unwrap();
        let rows = Rows::new(&s, (0..s.k.len()).collect());
        let mut host = Condensed::elastic_anchor(&s, &rows, &s.k).unwrap();
        #[cfg(feature = "cuda")]
        let mut device = crate::structure::cuda::Lu::new(&s, Some(&rows), true).unwrap();
        for (pass, count) in [3, 256, 257, 0, 7, 7, 1].into_iter().enumerate() {
            let mut values = s.k.clone();
            let mut hinges = Vec::new();
            for i in 0..count {
                let a = 2 * i + pass % 2;
                let change = if i % 2 == 0 { -1.2 } else { 0.75 };
                for j in [a, a + 1] {
                    for p in s.graph.col_range(j) {
                        let row = s.graph.row_idx()[p];
                        if row == a || row == a + 1 {
                            values[p] += if row == j { change } else { -change };
                        }
                    }
                }
                hinges.push(Hinge {
                    ends: [a as u32, a as u32 + 1],
                    change,
                });
            }
            let pairs = if pass == 4 {
                // Nonsymmetric full-Newton rescue on the same step size.
                values[1] += 0.12;
                host.update(&s, &rows, &values).unwrap();
                None
            } else {
                host.update_hinges(&s, &rows, &values, &hinges).unwrap();
                Some(hinges.as_slice())
            };
            let rhs: Vec<_> = (0..n).map(|j| (0.5 + j as f64 * 0.73).sin()).collect();
            let oracle = s.factor(&values).unwrap().apply(&rhs);
            let x = s
                .check_solution(&values, &rhs, host.apply(&rows, &rhs), None)
                .unwrap();
            assert!(x.iter().zip(&oracle).all(|(v, w)| (v - w).abs() < 1e-12));
            #[cfg(feature = "cuda")]
            {
                device
                    .factor_update(&s, &values, 1., (pass == 0).then_some(&s.k), pairs)
                    .unwrap();
                let y = device.checked_solve(&s, &values, &rhs, None).unwrap();
                assert!(y.iter().zip(&oracle).all(|(v, w)| (v - w).abs() < 1e-12));
                assert!(device.stats().full_retry.is_none());
            }
            #[cfg(not(feature = "cuda"))]
            let _ = pairs;
        }
        #[cfg(feature = "cuda")]
        assert_eq!(device.stats().hinge_factorizations, 5);
    }
}
