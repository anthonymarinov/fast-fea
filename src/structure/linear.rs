//! Shared compressed-column pattern for the elastic, mass and effective matrices.
use anyhow::{ensure, Context, Result};
use faer::{
    linalg::solvers::{PartialPivLu, Solve},
    sparse::{
        linalg::solvers::{Lu, SymbolicLu},
        SparseColMatRef, SymbolicSparseColMat,
    },
    Col, Side,
};
use std::collections::BTreeMap;

pub type Row = Vec<(usize, f64)>;

/// A row of the map from independent coordinates to physical coordinates.
pub fn dot(row: &Row, x: &[f64]) -> f64 {
    row.iter().map(|&(i, w)| x[i] * w).sum()
}

pub fn scatter(row: &Row, scale: f64, y: &mut [f64]) {
    for &(i, w) in row {
        y[i] += scale * w;
    }
}

/// Compensate sums at assembly time. A rigid diaphragm maps many beam
/// end forces onto the same entry, including opposing axial terms.
#[derive(Default)]
struct Sum {
    value: f64,
    low: f64,
}

impl Sum {
    fn add(&mut self, term: f64) {
        let sum = self.value + term;
        let z = sum - self.value;
        self.low += (self.value - (sum - z)) + (term - z);
        self.value = sum;
    }

    fn finish(self) -> f64 {
        self.value + self.low
    }
}

#[derive(Default)]
pub struct Assembly(BTreeMap<(usize, usize), [Sum; 2]>);

impl Assembly {
    /// Add a coefficient of T' A T. Keep the union of both graphs.
    pub fn add(&mut self, row: &Row, col: &Row, k: f64, m: f64) {
        if k == 0. && m == 0. {
            return;
        }
        for &(j, b) in col {
            for &(i, a) in row {
                let entry = self.0.entry((j, i)).or_default();
                entry[0].add(k * a * b);
                entry[1].add(m * a * b);
            }
        }
    }

    pub fn reserve(&mut self, row: &Row, col: &Row) {
        for &(j, _) in col {
            for &(i, _) in row {
                self.0.entry((j, i)).or_default();
            }
        }
    }

    pub fn finish(self, labels: &[String]) -> Result<System> {
        let n = labels.len();
        ensure!(n > 0, "no independent equations");
        let mut ptr = vec![0; n + 1];
        let mut rows = Vec::with_capacity(self.0.len());
        let mut k = Vec::with_capacity(self.0.len());
        let mut m = Vec::with_capacity(self.0.len());
        let mut mass_terms = Vec::new();
        for ((j, i), pair) in self.0 {
            let [a, b] = pair.map(Sum::finish);
            ensure!(
                a.is_finite() && b.is_finite(),
                "nonfinite matrix at {}",
                labels[j]
            );
            ptr[j + 1] += 1;
            rows.push(i);
            k.push(a);
            m.push(b);
            if b != 0. {
                mass_terms.push((i, j, b));
            }
        }
        for i in 0..n {
            ptr[i + 1] += ptr[i];
        }
        let graph = SymbolicSparseColMat::new_checked(n, n, ptr, None, rows);
        // A free body may give a roundoff-sized positive pivot. Reject initial
        // mechanisms even with a zero RHS. Never modify the actual solve.
        let mut check = k.clone();
        for (j, label) in labels.iter().enumerate() {
            let diag = graph
                .col_range(j)
                .find(|&p| graph.row_idx()[p] == j)
                .filter(|&p| k[p] > 0.)
                .with_context(|| format!("no stiffness at {label}"))?;
            check[diag] *= 1. - 1e-12;
        }
        SparseColMatRef::new(graph.as_ref(), &check)
            .sp_cholesky(Side::Lower)
            .with_context(|| {
                format!(
                    "initial mechanism or ill-conditioned frame, check restraints at {}",
                    labels.join(", ")
                )
            })?;
        let symbolic = SymbolicLu::try_new(graph.as_ref())?;
        Ok(System {
            graph,
            k,
            m,
            symbolic,
            mass_terms,
            #[cfg(feature = "cuda")]
            plans: Default::default(),
        })
    }
}

pub enum Factor {
    Sparse(Lu<usize, f64>),
    Dense(PartialPivLu<f64>),
}

impl Factor {
    pub fn apply(&self, rhs: &[f64]) -> Vec<f64> {
        let b = Col::from_fn(rhs.len(), |i| rhs[i]);
        let x = match self {
            Self::Sparse(f) => f.solve(b),
            Self::Dense(f) => f.solve(b),
        };
        (0..rhs.len()).map(|i| x[i]).collect()
    }

    pub fn apply_columns(&self, b: &mut faer::Mat<f64>) {
        match self {
            Self::Sparse(f) => f.solve_in_place(b),
            Self::Dense(f) => f.solve_in_place(b),
        }
    }
}

pub struct System {
    pub graph: SymbolicSparseColMat<usize>,
    pub k: Vec<f64>,
    pub m: Vec<f64>,
    symbolic: SymbolicLu<usize>,
    mass_terms: Vec<(usize, usize, f64)>,
    #[cfg(feature = "cuda")]
    pub plans: std::sync::OnceLock<super::cuda::Plans>,
}

impl System {
    /// Nodal mass occupies a small subset of the tangent graph. Preserve
    /// CSC order and all off-diagonal terms from the constraint transform.
    pub fn inertia(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.; x.len()];
        for &(i, j, m) in &self.mass_terms {
            y[i] += m * x[j];
        }
        y
    }

    pub fn multiply(&self, values: &[f64], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.; x.len()];
        for (j, &v) in x.iter().enumerate() {
            for p in self.graph.col_range(j) {
                y[self.graph.row_idx()[p]] += values[p] * v;
            }
        }
        y
    }
    /// Recover low bits lost to cancellation in nearly balanced rows. Use
    /// TwoSum for the running sum and FMA for each product's rounding error.
    pub fn accurate_multiply(&self, values: &[f64], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.; x.len()];
        let mut low = vec![0.; x.len()];
        for (j, &v) in x.iter().enumerate() {
            for p in self.graph.col_range(j) {
                let i = self.graph.row_idx()[p];
                let term = values[p] * v;
                let sum = y[i] + term;
                let z = sum - y[i];
                low[i] += (y[i] - (sum - z)) + (term - z) + values[p].mul_add(v, -term);
                y[i] = sum;
            }
        }
        for (v, correction) in y.iter_mut().zip(low) {
            *v += correction;
        }
        y
    }

    pub fn dense_factor(&self, values: &[f64]) -> Result<Factor> {
        let n = self.graph.ncols();
        ensure!(n <= 512, "dense history solver limited to 512 equations");
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite tangent");
        let mut matrix = faer::Mat::<f64>::zeros(n, n);
        for j in 0..n {
            for p in self.graph.col_range(j) {
                matrix[(self.graph.row_idx()[p], j)] = values[p];
            }
        }
        let lu = matrix.partial_piv_lu();
        ensure!(
            (0..n).all(|i| lu.U()[(i, i)].is_normal()),
            "singular dense factor"
        );
        Ok(Factor::Dense(lu))
    }

    pub fn factor(&self, values: &[f64]) -> Result<Factor> {
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite tangent");
        Lu::try_new_with_symbolic(
            self.symbolic.clone(),
            SparseColMatRef::new(self.graph.as_ref(), values),
        )
        .map(Factor::Sparse)
        .context("sparse LU factorization failed")
    }

    pub fn solve(&self, lu: &Factor, values: &[f64], rhs: &[f64]) -> Result<Vec<f64>> {
        self.check_solution(values, rhs, lu.apply(rhs), None)
    }

    pub fn check_solution(
        &self,
        values: &[f64],
        rhs: &[f64],
        x: Vec<f64>,
        elapsed: Option<&mut f64>,
    ) -> Result<Vec<f64>> {
        let start = elapsed.as_ref().map(|_| std::time::Instant::now());
        ensure!(
            x.iter().chain(rhs).all(|v| v.is_finite()),
            "nonfinite linear solution or load"
        );
        let mut scale = vec![0.; rhs.len()];
        let mut ax = vec![0.; rhs.len()];
        for (j, &v) in x.iter().enumerate() {
            for p in self.graph.col_range(j) {
                let i = self.graph.row_idx()[p];
                let term = values[p] * v;
                ax[i] += term;
                scale[i] += term.abs();
            }
        }
        // Cancellation can leave whole rows at roundoff in symmetric frames.
        // Bound that noise by the scale of this solve, including for tiny loads.
        let noise = 128. * f64::EPSILON * scale.iter().copied().fold(0., f64::max);
        for (i, &b) in rhs.iter().enumerate() {
            ensure!(
                scale[i].is_finite() && (ax[i] - b).abs() <= 1e-9 * (scale[i] + b.abs()) + noise,
                "linear residual check failed at equation {i}"
            );
        }
        if let (Some(seconds), Some(start)) = (elapsed, start) {
            *seconds += start.elapsed().as_secs_f64();
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tied_axial_forces_cancel_without_erasing_lateral_stiffness() {
        let mut a = Assembly::default();
        let master = vec![(0, 1.)];
        a.add(&master, &master, 1., 2.);
        // Both ends of a very stiff axial member translate with the floor.
        // Its four contributions to the master entry must sum to zero.
        for k in [1e17, -1e17, -1e17, 1e17] {
            a.add(&master, &master, k, 0.);
        }
        let s = a.finish(&["floor.x".into()]).unwrap();
        assert_eq!(s.k, [1.]);
        assert_eq!(s.m, [2.]);
    }

    #[test]
    fn inertia_preserves_eccentric_coupling_in_constraint_order() {
        let mut a = Assembly::default();
        for i in 0..3 {
            a.add(&vec![(i, 1.)], &vec![(i, 1.)], 1., 0.);
        }
        let offset = vec![(0, 1.), (2, -3.)];
        a.add(&offset, &offset, 0., 2.);
        let s = a.finish(&["x".into(), "y".into(), "rz".into()]).unwrap();
        let x = [2., 100., -1.];
        assert_eq!(s.inertia(&x), [10., 0., -30.]);
        assert_eq!(s.inertia(&x), s.multiply(&s.m, &x));
    }

    #[test]
    fn compensated_rows_recover_cancellation_and_product_roundoff() {
        let mut a = Assembly::default();
        for i in 0..3 {
            for j in 0..3 {
                a.add(
                    &vec![(i, 1.)],
                    &vec![(j, 1.)],
                    if i == j { 4. } else { 1. },
                    0.,
                );
            }
        }
        let s = a.finish(&["x".into(), "y".into(), "z".into()]).unwrap();
        let x = [1e16, 1., -1e16];
        assert_eq!(s.multiply(&s.k, &x)[1], 4.);
        let x = [1e17, 1., -1e17];
        assert_eq!(s.multiply(&s.k, &x)[1], 0.);
        assert_eq!(s.accurate_multiply(&s.k, &x)[1], 4.);
        let mut k = s.k.clone();
        let e = f64::EPSILON;
        k[1] = 1. + e;
        let x = [1. - e, 0., -1.];
        assert_eq!(s.accurate_multiply(&k, &x)[1], -e * e);
    }

    #[test]
    fn portal_matches_dense_solve() {
        let input: crate::structure::model::Input =
            serde_json::from_str(include_str!("../../benchmarks/seismic/b1.json")).unwrap();
        let model = input.compile().unwrap();
        let s = &model.system;
        let n = s.graph.ncols();
        let mut dense = faer::Mat::<f64>::zeros(n, n);
        for j in 0..n {
            for p in s.graph.col_range(j) {
                dense[(s.graph.row_idx()[p], j)] = s.k[p];
            }
        }
        let rhs: Vec<_> = (1..=n).map(|i| 1000. * i as f64).collect();
        let expected = dense.partial_piv_lu().solve(Col::from_fn(n, |i| rhs[i]));
        let actual = s.solve(&s.factor(&s.k).unwrap(), &s.k, &rhs).unwrap();
        for (i, v) in actual.iter().enumerate() {
            assert!((v - expected[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn pivoted_solve_handles_indefinite_and_rejects_singular() {
        let mut a = Assembly::default();
        for i in 0..2 {
            for j in 0..2 {
                a.add(
                    &vec![(i, 1.)],
                    &vec![(j, 1.)],
                    if i == j { 2. } else { 1. },
                    0.,
                );
            }
        }
        let s = a.finish(&["x".into(), "y".into()]).unwrap();
        let k = [0., 1., 1., 0.];
        let lu = s.factor(&k).unwrap();
        assert_eq!(s.solve(&lu, &k, &[2., 1.]).unwrap(), [1., 2.]);
        let dense = s.dense_factor(&k).unwrap();
        assert_eq!(s.solve(&dense, &k, &[2., 1.]).unwrap(), [1., 2.]);
        let bad = [1.; 4];
        assert!(s.dense_factor(&bad).is_err());
        assert!(s
            .factor(&bad)
            .and_then(|lu| s.solve(&lu, &bad, &[1., 2.]))
            .is_err());
    }
}
