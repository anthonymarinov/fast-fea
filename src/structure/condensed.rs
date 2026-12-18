//! A matched CPU implementation of the row update used by CUDA. The anchor
//! uses the ordinary sparse factorization. Only the update matrix is dense.
use super::linear::{Factor, System};
use anyhow::{ensure, Result};
use faer::{
    linalg::solvers::{PartialPivLu, Solve},
    Col, Mat,
};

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
            self.ids.len() <= 4096 && n.saturating_mul(self.ids.len()) <= 16_000_000,
            "condensation limited to 4096 changing rows and 16000000 influence entries"
        );
        Ok(())
    }

    pub fn eligible(&self, n: usize) -> bool {
        !self.ids.is_empty() && self.ids.len() * 2 < n
    }
}

pub struct Condensed {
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
        Ok(Self {
            full: s.factor(values)?,
            base: rows.positions.iter().map(|&p| values[p]).collect(),
            delta: vec![0.; rows.positions.len()],
            influence: None,
            reduced: None,
            active: Vec::with_capacity(rows.ids.len()),
        })
    }

    pub fn update(&mut self, s: &System, rows: &Rows, values: &[f64]) -> Result<()> {
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite tangent");
        self.reduced = None;
        rows.differences(&self.base, values, &mut self.delta, &mut self.active);
        if self.active.is_empty() {
            return Ok(());
        }
        let rank = rows.ids.len();
        let h = self.influence.get_or_insert_with(|| {
            let mut h = Mat::zeros(s.graph.ncols(), rank);
            for (j, &i) in rows.ids.iter().enumerate() {
                h[(i as usize, j)] = 1.;
            }
            self.full.apply_columns(&mut h);
            h
        });
        let rank = self.active.len();
        let matrix = Mat::from_fn(rank, rank, |i, j| {
            f64::from(i == j)
                + rows.project(
                    &self.delta,
                    h.col_as_slice(self.active[j] as usize),
                    self.active[i] as usize,
                )
        });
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
        const R: usize = 131;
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
        #[cfg(feature = "cuda")]
        let mut device =
            gpu.then(|| crate::structure::cuda::Lu::new(&s, Some(&rows), true).unwrap());
        let expected: Vec<_> = (0..N).map(|i| ((11 * i % 19) as f64 - 8.) / 3.).collect();
        for (step, count) in [0, 1, 31, 32, 33, 33, 65, 64, 63, 127, 128, 129, R, 0, 1]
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
            cpu.update(&s, &rows, &values).unwrap();
            assert_eq!(cpu.active.len(), count);
            let x = s
                .check_solution(&values, &b, cpu.apply(&rows, &b), None)
                .unwrap();
            assert!(x.iter().zip(&oracle).all(|(x, y)| (x - y).abs() < 1e-12));
            #[cfg(feature = "cuda")]
            if let Some(lu) = &mut device {
                lu.factor(&s, &values, 1., (step == 0).then_some(s.k.as_slice()))
                    .unwrap();
                let x = lu.checked_solve(&s, &values, &b, None).unwrap();
                assert!(x.iter().zip(&oracle).all(|(x, y)| (x - y).abs() < 1e-12));
                assert!(lu.stats().full_retry.is_none());
            }
        }
        #[cfg(not(feature = "cuda"))]
        assert!(!gpu);
    }

    #[test]
    fn compact_updates_match_fresh_sparse_lu() {
        changing_support(cfg!(feature = "cuda"));
    }
}
