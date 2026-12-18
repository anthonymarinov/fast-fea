//! A matched CPU implementation of the row update used by CUDA. The anchor
//! uses the ordinary sparse factorization. Only the update matrix is dense.
use super::linear::{Factor, System};
use anyhow::{ensure, Result};
use faer::{
    linalg::solvers::{PartialPivLu, Solve},
    Col, Mat,
};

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
        })
    }

    pub fn update(&mut self, s: &System, rows: &Rows, values: &[f64]) -> Result<()> {
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite tangent");
        self.reduced = None;
        for ((v, &base), &p) in self.delta.iter_mut().zip(&self.base).zip(&rows.positions) {
            *v = values[p] - base;
        }
        if self.delta.iter().all(|&v| v == 0.) {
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
        let matrix = Mat::from_fn(rank, rank, |i, j| {
            f64::from(i == j) + rows.project(&self.delta, h.col_as_slice(j), i)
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
            let z = reduced.solve(Col::from_fn(rows.ids.len(), |i| {
                rows.project(&self.delta, &y, i)
            }));
            for j in 0..rows.ids.len() {
                let v = z[j];
                for (value, &a) in y.iter_mut().zip(h.col_as_slice(j)) {
                    *value -= a * v;
                }
            }
        }
        y
    }
}
