//! Shared compressed-column pattern for the elastic, mass and effective matrices.
use anyhow::{ensure, Context, Result};
use faer::{
    linalg::solvers::{PartialPivLu, Solve},
    sparse::{
        linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu},
        FaerError, SparseColMatRef, SymbolicSparseColMat,
    },
    Col, Side,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

/// Check the entire slice without a branch per coefficient. A bitwise
/// reduction lets the compiler test several finite values at a time.
pub fn finite(x: &[f64]) -> bool {
    x.iter().fold(true, |ok, v| ok & v.is_finite())
}

pub type Row = Vec<(usize, f64)>;

/// A row of the map from independent coordinates to physical coordinates.
pub fn dot(row: &[(usize, f64)], x: &[f64]) -> f64 {
    row.iter().map(|&(i, w)| x[i] * w).sum()
}

pub fn scatter(row: &[(usize, f64)], scale: f64, y: &mut [f64]) {
    for &(i, w) in row {
        y[i] += scale * w;
    }
}

/// Compensate sums at assembly time. A rigid diaphragm maps many beam
/// end forces onto the same entry, including opposing axial terms.
#[derive(Default)]
pub(super) struct Sum {
    value: f64,
    low: f64,
}

impl Sum {
    pub(super) fn add(&mut self, term: f64) {
        let sum = self.value + term;
        let z = sum - self.value;
        self.low += (self.value - (sum - z)) + (term - z);
        self.value = sum;
    }

    pub(super) fn finish(self) -> f64 {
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
        // The stability check and elastic CPU anchors have the same pattern.
        // Keep the ordering, but never reuse the perturbed numeric factor.
        let elastic_symbolic = SymbolicLlt::try_new(graph.as_ref(), Side::Lower)?;
        Llt::try_new_with_symbolic(
            elastic_symbolic.clone(),
            SparseColMatRef::new(graph.as_ref(), &check),
            Side::Lower,
        )
        .with_context(|| {
            format!(
                "initial mechanism or ill-conditioned frame, check restraints at {}",
                labels.join(", ")
            )
        })?;
        Ok(System {
            graph,
            k,
            m,
            elastic_symbolic,
            symbolic: OnceLock::new(),
            mass_terms,
            forces: OnceLock::new(),
            #[cfg(feature = "cuda")]
            plans: Default::default(),
            #[cfg(feature = "cuda")]
            block_symbolic: OnceLock::new(),
        })
    }
}

/// Preserve a finite rejected system through the Newton/cutback error
/// chain. Only a terminal failure is written to the case output directory.
#[derive(Debug, serde::Serialize)]
pub(super) struct RejectedCorrection {
    equation: usize,
    ax: f64,
    scale: f64,
    limit: f64,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<f64>,
    rhs: Vec<f64>,
    correction: Vec<f64>,
}

impl std::fmt::Display for RejectedCorrection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f,"linear residual check failed at equation {}, Ax={:e}, rhs={:e}, scale={:e}, limit={:e}",
            self.equation,self.ax,self.rhs[self.equation],self.scale,self.limit)
    }
}

impl std::error::Error for RejectedCorrection {}

pub enum Factor {
    Sparse(Lu<usize, f64>),
    Cholesky(Llt<usize, f64>),
    Dense(PartialPivLu<f64>),
}

impl Factor {
    pub fn apply(&self, rhs: &[f64]) -> Vec<f64> {
        let b = Col::from_fn(rhs.len(), |i| rhs[i]);
        let x = match self {
            Self::Sparse(f) => f.solve(b),
            Self::Dense(f) => f.solve(b),
            Self::Cholesky(f) => f.solve(b),
        };
        (0..rhs.len()).map(|i| x[i]).collect()
    }

    pub fn apply_columns(&self, b: &mut faer::Mat<f64>) {
        // Limit the number of simultaneous permutation/solve work vectors.
        let batch = super::condensed::batch_columns(b.nrows(), b.ncols()).max(1);
        for start in (0..b.ncols()).step_by(batch) {
            let count = batch.min(b.ncols() - start);
            let view = b.subcols_mut(start, count);
            match self {
                Self::Sparse(f) => f.solve_in_place(view),
                Self::Dense(f) => f.solve_in_place(view),
                Self::Cholesky(f) => f.solve_in_place(view),
            }
        }
    }
}

pub struct System {
    pub graph: SymbolicSparseColMat<usize>,
    pub k: Vec<f64>,
    pub m: Vec<f64>,
    elastic_symbolic: SymbolicLlt<usize>,
    // CUDA and elastic CPU histories need no unsymmetric LU analysis.
    symbolic: OnceLock<Result<SymbolicLu<usize>, FaerError>>,
    mass_terms: Vec<(usize, usize, f64)>,
    forces: OnceLock<Arc<Forces>>,
    #[cfg(feature = "cuda")]
    pub plans: OnceLock<super::cuda::Plans>,
    #[cfg(feature = "cuda")]
    pub block_symbolic:
        OnceLock<Result<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>, FaerError>>,
}

/// The first Rayleigh pair in a model can share its damping matrix and
/// paired elastic/viscous products. Other pairs get private coefficients.
pub struct Forces {
    rayleigh: [f64; 2],
    pub damping: Vec<f64>,
    tiles: Vec<Tile>,
    groups: Vec<ForceGroup>,
}

struct ForceGroup {
    rows: [usize; 4],
    tiles: std::ops::Range<usize>,
}

/// Four independent rows at the same position in their column-ordered sums.
#[derive(Clone, Default)]
struct Tile {
    cols: [usize; 4],
    weights: [[f64; 2]; 4],
}

impl Forces {
    fn new(s: &System, rayleigh: [f64; 2]) -> Self {
        // Rayleigh damping uses the initial, unstressed elastic stiffness.
        let [alpha, eta] = rayleigh;
        let damping: Vec<_> =
            s.k.iter()
                .zip(&s.m)
                .map(|(k, m)| alpha * m + eta * k)
                .collect();
        let n = s.graph.ncols();
        let mut counts = vec![0usize; n];
        for (p, &i) in s.graph.row_idx().iter().enumerate() {
            if s.k[p] != 0. || damping[p] != 0. {
                counts[i] += 1;
            }
        }
        // Sort only the destination rows. Within a group each lane is one
        // equation, padded with zero coefficients up to the longest row.
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(counts[i]));
        let mut next = vec![(0, 0); n];
        let mut groups = Vec::with_capacity(n.div_ceil(4));
        let mut end = 0;
        for rows in order.chunks(4) {
            let start = end;
            end += counts[rows[0]];
            let mut ids = [n; 4];
            for (lane, &i) in rows.iter().enumerate() {
                ids[lane] = i;
                next[i] = (start, lane);
            }
            groups.push(ForceGroup {
                rows: ids,
                tiles: start..end,
            });
        }
        // Scatter once in original CSC order. No per-row allocations or
        // changes to summation order, even for nonsymmetric coefficients.
        let mut tiles = vec![Tile::default(); end];
        for j in 0..n {
            for p in s.graph.col_range(j) {
                if s.k[p] != 0. || damping[p] != 0. {
                    let (slot, lane) = &mut next[s.graph.row_idx()[p]];
                    tiles[*slot].cols[*lane] = j;
                    tiles[*slot].weights[*lane] = [s.k[p], damping[p]];
                    *slot += 1;
                }
            }
        }
        Self {
            rayleigh,
            damping,
            tiles,
            groups,
        }
    }

    pub fn apply(&self, q: &[f64], v: &[f64]) -> (Vec<f64>, Vec<f64>) {
        self.products::<false>(q, v, None)
    }

    pub fn refined(&self, q: &[f64], v: &[f64], tail: &[[f64; 2]]) -> (Vec<f64>, Vec<f64>) {
        self.precise(q, v, Some(tail))
    }

    pub fn compensated(&self, q: &[f64], v: &[f64]) -> (Vec<f64>, Vec<f64>) {
        self.precise(q, v, None)
    }

    fn precise(&self, q: &[f64], v: &[f64], tail: Option<&[[f64; 2]]>) -> (Vec<f64>, Vec<f64>) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: verified CPU and OS support for FMA above.
            return unsafe { self.compensated_fma(q, v, tail) };
        }
        self.products::<true>(q, v, tail)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    fn compensated_fma(
        &self,
        q: &[f64],
        v: &[f64],
        tail: Option<&[[f64; 2]]>,
    ) -> (Vec<f64>, Vec<f64>) {
        self.products::<true>(q, v, tail)
    }

    // Keep the two coefficients and both inputs adjacent. Each lane
    // accumulates independently. Only product roundoff uses fused arithmetic.
    #[inline(always)]
    fn products<const ACCURATE: bool>(
        &self,
        q: &[f64],
        v: &[f64],
        tail: Option<&[[f64; 2]]>,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = q.len();
        let x: Vec<_> = q.iter().zip(v).map(|(&a, &b)| [a, b]).collect();
        let mut internal = vec![0.; n];
        let mut viscous = vec![0.; n];
        for group in &self.groups {
            let mut sums = [[0.; 2]; 4];
            let mut low = [0.; 4];
            let mut damping_low = [0.; 4];
            for t in &self.tiles[group.tiles.clone()] {
                for lane in 0..4 {
                    let [a, b] = x[t.cols[lane]];
                    let [k, c] = t.weights[lane];
                    let [f, d] = &mut sums[lane];
                    let term = k * a;
                    let sum = *f + term;
                    if ACCURATE {
                        let z = sum - *f;
                        low[lane] += (*f - (sum - z)) + (term - z) + k.mul_add(a, -term);
                        if let Some(tail) = tail {
                            let [qa, vb] = tail[t.cols[lane]];
                            low[lane] += k * qa;
                            let term = c * b;
                            let sum = *d + term;
                            let z = sum - *d;
                            damping_low[lane] +=
                                (*d - (sum - z)) + (term - z) + c.mul_add(b, -term) + c * vb;
                        }
                    }
                    *f = sum;
                    *d += c * b;
                }
            }
            for (lane, &i) in group.rows.iter().enumerate() {
                if i < n {
                    internal[i] = if ACCURATE {
                        sums[lane][0] + low[lane]
                    } else {
                        sums[lane][0]
                    };
                    viscous[i] = if tail.is_some() {
                        sums[lane][1] + damping_low[lane]
                    } else {
                        sums[lane][1]
                    };
                }
            }
        }
        (internal, viscous)
    }
}

impl System {
    pub fn forces(&self, rayleigh: [f64; 2]) -> Arc<Forces> {
        let build = || Arc::new(Forces::new(self, rayleigh));
        let first = self.forces.get_or_init(build);
        if first.rayleigh == rayleigh {
            first.clone()
        } else {
            build()
        }
    }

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
    #[cfg(test)]
    fn accurate_multiply(&self, values: &[f64], x: &[f64]) -> Vec<f64> {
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

    pub fn elastic_factor(&self, values: &[f64]) -> Result<Factor> {
        ensure!(
            values.len() == self.k.len() && finite(values),
            "invalid elastic operator"
        );
        Llt::try_new_with_symbolic(
            self.elastic_symbolic.clone(),
            SparseColMatRef::new(self.graph.as_ref(), values),
            Side::Lower,
        )
        .map(Factor::Cholesky)
        .context("elastic anchor is not positive definite")
    }

    pub fn dense_factor(&self, values: &[f64]) -> Result<Factor> {
        let n = self.graph.ncols();
        ensure!(n <= 512, "dense history solver limited to 512 equations");
        ensure!(finite(values), "nonfinite tangent");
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
        ensure!(finite(values), "nonfinite tangent");
        Lu::try_new_with_symbolic(
            self.symbolic
                .get_or_init(|| SymbolicLu::try_new(self.graph.as_ref()))
                .clone()?,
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
        let n = self.graph.ncols();
        ensure!(
            rhs.len() == n && x.len() == n && values.len() == self.k.len(),
            "invalid linear solution dimensions"
        );
        ensure!(
            finite(&x) && finite(rhs),
            "nonfinite linear solution or load"
        );
        // The two row sums have the same indirect index. Keep both in
        // one cache line and preserve the original CSC accumulation order.
        let mut rows = vec![[0.; 2]; n];
        for (j, &v) in x.iter().enumerate() {
            let range = self.graph.col_range(j);
            // Each group updates four distinct equations. Keep column order
            // across groups and include every remainder, even stored zeros.
            let (indices, tail) = self.graph.row_idx()[range.clone()].as_chunks::<4>();
            let (coefficients, rest) = values[range].as_chunks::<4>();
            for (ids, block) in indices.iter().zip(coefficients) {
                for k in 0..4 {
                    let term = block[k] * v;
                    let pair = &mut rows[ids[k]];
                    pair[0] += term;
                    pair[1] += term.abs();
                }
            }
            for (&i, &a) in tail.iter().zip(rest) {
                let term = a * v;
                let pair = &mut rows[i];
                pair[0] += term;
                pair[1] += term.abs();
            }
        }
        // Cancellation can leave whole rows at roundoff in symmetric frames.
        // Bound that noise by the scale of this solve, including for tiny loads.
        let mut partial = [0_f64; 4];
        let (groups, tail) = rows.as_chunks::<4>();
        for group in groups {
            for lane in 0..4 {
                let scale = group[lane][1];
                if scale > partial[lane] {
                    partial[lane] = scale;
                }
            }
        }
        let max = tail.iter().map(|r| r[1]).chain(partial).fold(0., f64::max);
        let noise = 128. * f64::EPSILON * max;
        for (i, (&[ax, scale], &b)) in rows.iter().zip(rhs).enumerate() {
            let limit = 1e-9 * (scale + b.abs()) + noise;
            ensure!(limit.is_finite() && ax.is_finite(),
                "nonfinite linear residual at equation {i}, Ax={ax:e}, rhs={b:e}, scale={scale:e}, limit={limit:e}");
            if (ax - b).abs() > limit {
                return Err(RejectedCorrection {
                    equation: i,
                    ax,
                    scale,
                    limit,
                    col_ptr: self.graph.col_ptr().to_vec(),
                    row_idx: self.graph.row_idx().to_vec(),
                    values: values.to_vec(),
                    rhs: rhs.to_vec(),
                    correction: x,
                }
                .into());
            }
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
    fn symbolic_reuse_keeps_numerics_private_between_workers() {
        let mut a = Assembly::default();
        for i in 0..4 {
            let r = vec![(i, 1.)];
            a.add(&r, &r, 4., 0.);
            if i > 0 {
                let l = vec![(i - 1, 1.)];
                a.add(&l, &r, -1., 0.);
                a.add(&r, &l, -1., 0.);
            }
        }
        let s = a.finish(&vec![String::new(); 4]).unwrap();
        let expected = [2., -1., 0.25, 7.];
        let b = s.multiply(&s.k, &expected);
        let lu = s.elastic_factor(&s.k).unwrap();
        let x = s.solve(&lu, &s.k, &b).unwrap();
        assert!(x.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-13));
        assert!(s.symbolic.get().is_none());
        std::thread::scope(|scope| {
            for i in 0..4 {
                let s = &s;
                scope.spawn(move || {
                    let mut values = s.k.clone();
                    values[0] += i as f64;
                    for elastic in [true, false] {
                        if !elastic {
                            values[1] -= 1.;
                        }
                        let load = s.multiply(&values, &expected);
                        let factor = if elastic {
                            s.elastic_factor(&values)
                        } else {
                            s.factor(&values)
                        }
                        .unwrap();
                        let x = s.solve(&factor, &values, &load).unwrap();
                        assert!(x.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-13));
                    }
                });
            }
        });
        assert!(s.symbolic.get().unwrap().is_ok());
    }

    #[test]
    fn terminal_rejection_retains_the_exact_unsymmetric_system() {
        let mut a = Assembly::default();
        for i in 0..2 {
            for j in 0..2 {
                a.add(
                    &vec![(i, 1.)],
                    &vec![(j, 1.)],
                    if i == j { 3. } else { -1. },
                    0.,
                );
            }
        }
        let s = a.finish(&["x".into(), "y".into()]).unwrap();
        let values = [4., -1., 0.125, 3.];
        let rhs = [4.25, 5.];
        let x = vec![1., 2.001];
        let err = s
            .check_solution(&values, &rhs, x.clone(), None)
            .unwrap_err()
            .context("failed dt");
        let out = std::env::temp_dir().join(format!("fast-fea-rejection-{}", std::process::id()));
        std::fs::create_dir(&out).unwrap();
        let mut status = serde_json::json!({});
        super::super::write_rejection(&out, 1, &err, &mut status);
        assert_eq!(status["linear_rejection"], "case-0001.linear.json");
        let data: serde_json::Value =
            super::super::read(&out.join("case-0001.linear.json")).unwrap();
        assert_eq!(data["col_ptr"], serde_json::json!([0, 2, 4]));
        assert_eq!(data["row_idx"], serde_json::json!([0, 1, 0, 1]));
        assert_eq!(data["equation"], 0);
        assert_eq!(data["values"], serde_json::json!(values));
        assert_eq!(data["rhs"], serde_json::json!(rhs));
        assert_eq!(data["correction"], serde_json::json!(x));
        let ax = s.multiply(&values, &x);
        assert_eq!(data["ax"], ax[0]);
        assert!((ax[0] - rhs[0]).abs() > data["limit"].as_f64().unwrap());
        std::fs::remove_dir_all(&out).unwrap();
        let mut status = serde_json::json!({});
        super::super::write_rejection(&out, 1, &err, &mut status);
        assert!(status["linear_rejection_error"].is_string());
        assert!(status.get("linear_rejection").is_none());
    }

    #[test]
    fn finite_checks_every_lane_and_tail() {
        let mut v = [f64::MAX; 67];
        assert!(finite(&v));
        assert!(finite(&[]));
        for i in 0..v.len() {
            for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                v[i] = x;
                assert!(!finite(&v));
            }
            v[i] = f64::MIN_POSITIVE;
        }
        assert!(finite(&v));
    }

    #[test]
    fn grouped_checks_recover_scalar_products_scales_and_first_failure() {
        // Sweep a complete group, every tail length, and a second group.
        for n in 4..=11 {
            let mut a = Assembly::default();
            let unit = |i| vec![(i, 1.)];
            for i in 0..n {
                a.add(&unit(i), &unit(i), 2., 0.);
                for j in 0..n {
                    a.reserve(&unit(i), &unit(j));
                }
            }
            let s = a.finish(&vec![String::new(); n]).unwrap();
            let x: Vec<_> = (0..n).map(|i| ((i + 1) as f64).sin()).collect();
            for peak in 0..n {
                let values: Vec<_> = (0..n * n)
                    .map(|p| {
                        let w = if p % n == peak { 100. } else { 1. };
                        w * ((p + 2) as f64).cos()
                    })
                    .collect();
                let load = s.multiply(&values, &x);
                let mut scales = vec![0.; n];
                for (j, &v) in x.iter().enumerate() {
                    for p in s.graph.col_range(j) {
                        scales[s.graph.row_idx()[p]] += (values[p] * v).abs();
                    }
                }
                let noise = 128. * f64::EPSILON * scales.iter().copied().fold(0., f64::max);
                assert_eq!(
                    s.check_solution(&values, &load, x.clone(), None).unwrap(),
                    x
                );
                for i in 0..n {
                    let mut bad = load.clone();
                    for b in &mut bad[i..] {
                        *b += 1.;
                    }
                    let error = s
                        .check_solution(&values, &bad, x.clone(), None)
                        .unwrap_err();
                    let rejected = error.downcast_ref::<RejectedCorrection>().unwrap();
                    assert_eq!(rejected.equation, i);
                    assert_eq!(rejected.ax.to_bits(), load[i].to_bits());
                    assert_eq!(rejected.scale.to_bits(), scales[i].to_bits());
                    let limit = 1e-9 * (scales[i] + bad[i].abs()) + noise;
                    assert_eq!(rejected.limit.to_bits(), limit.to_bits());
                }
            }
        }
    }

    #[test]
    fn full_equation_check_preserves_scale_and_rejects_bad_corrections() {
        let mut a = Assembly::default();
        for i in 0..2 {
            for j in 0..2 {
                a.add(
                    &vec![(i, 1.)],
                    &vec![(j, 1.)],
                    if i == j { 2. } else { -1. },
                    0.,
                );
            }
        }
        let s = a.finish(&["x".into(), "y".into()]).unwrap();
        // Row zero cancels exactly. Its tolerance must use both absolute
        // products, even when every displacement and load is tiny.
        for scale in [1e-80, -1., 1e80] {
            let x = vec![scale, 2. * scale];
            let check =
                |error| s.check_solution(&s.k, &[error * scale, 3. * scale], x.clone(), None);
            assert_eq!(check(3.99e-9).unwrap(), x);
            let failure = check(4.01e-9).unwrap_err().to_string();
            for field in ["equation 0", "Ax=", "rhs=", "scale=", "limit="] {
                assert!(failure.contains(field), "{failure}");
            }
        }
        // A finite product and load can still overflow their sum. Never
        // accept a correction on the basis of an infinite error bound.
        let bad = |k: &[f64], b: &[f64], x: Vec<f64>| {
            assert!(s.check_solution(k, b, x, None).is_err());
        };
        bad(&[1., 0., 0., 1.], &[-f64::MAX, 0.], vec![f64::MAX, 0.]);
        bad(&s.k, &[0., 0.], vec![0., f64::NAN]);
        bad(&s.k, &[0., f64::INFINITY], vec![0., 0.]);
        bad(&s.k, &[0., 0.], vec![0.]);
        bad(&s.k, &[0.], vec![0., 0.]);
        bad(&s.k[..3], &[0., 0.], vec![0., 0.]);
    }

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
    fn concurrent_force_products_require_the_same_rayleigh_pair() {
        let mut a = Assembly::default();
        a.add(&vec![(0, 1.)], &vec![(0, 1.)], 5., 3.);
        let s = a.finish(&["x".into()]).unwrap();
        let coeff = [0.25, 0.125];
        let first = std::thread::scope(|scope| {
            let handles = (0..4)
                .map(|_| scope.spawn(|| s.forces(coeff)))
                .collect::<Vec<_>>();
            let all: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            assert!(all.iter().all(|f| Arc::ptr_eq(f, &all[0])));
            all[0].clone()
        });
        for other in [[0.25_f64.next_up(), 0.125], [0.25, 0.125_f64.next_up()]] {
            let private = s.forces(other);
            assert!(!Arc::ptr_eq(&first, &private));
            assert_eq!(private.damping, [other[0] * 3. + other[1] * 5.]);
            assert!(Arc::ptr_eq(&first, &s.forces(coeff)));
        }
    }

    #[test]
    fn paired_forces_match_separate_products_bit_for_bit() {
        let mut a = Assembly::default();
        let dof = |i| vec![(i, 1.)];
        for i in 0..5 {
            a.add(&dof(i), &dof(i), 4., 1.);
            for j in 0..5 {
                a.reserve(&dof(i), &dof(j));
            }
        }
        // Stiffness-only and mass-only couplings occupy different positions.
        for i in [0, 2] {
            a.add(&dof(i), &dof(1), 1., 0.);
            a.add(&dof(1), &dof(i), 1., 0.);
        }
        let offset = vec![(1, 1.), (4, -2.)];
        a.add(&offset, &offset, 0., 3.);
        let s = a.finish(&vec![String::new(); 5]).unwrap();
        for (alpha, beta) in [(0., 0.), (0.03, 0.), (0., 0.01), (0.03, 0.01)] {
            let c: Vec<_> =
                s.k.iter()
                    .zip(&s.m)
                    .map(|(k, m)| alpha * m + beta * k)
                    .collect();
            let forces = s.forces([alpha, beta]);
            assert_eq!(forces.damping, c);
            let terms = forces
                .tiles
                .iter()
                .flat_map(|t| &t.weights)
                .filter(|&&[k, c]| k != 0. || c != 0.)
                .count();
            assert_eq!(terms, if alpha == 0. { 9 } else { 11 });
            for scale in [0., 1., 1e-30, 1e17] {
                let q = [scale, 1., -scale, -0., 0.25];
                let v = [-scale, -1., scale, 0.5, -0.4];
                check_products(&s, &forces, &q, &v);
            }
        }
    }

    fn check_products(s: &System, forces: &Forces, q: &[f64], v: &[f64]) {
        let expected = s.accurate_multiply(&s.k, q);
        let ordinary = s.multiply(&s.k, q);
        let damping = s.multiply(&forces.damping, v);
        // Exercise the portable implementation even on hosts with FMA.
        for ((f, d), elastic) in [
            (forces.apply(q, v), &ordinary),
            (forces.compensated(q, v), &expected),
            (forces.products::<true>(q, v, None), &expected),
        ] {
            for (got, want) in [(f, elastic), (d, &damping)] {
                assert_eq!(got.len(), want.len());
                for (a, b) in got.iter().zip(want) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    #[test]
    fn paired_forces_keep_column_order_for_irregular_and_asymmetric_maps() {
        let mut a = Assembly::default();
        let dof = |i| vec![(i, 1.)];
        let n = 137;
        for i in 0..n {
            a.add(&dof(i), &dof(i), 512., 1.);
            for j in 0..n {
                if (i + j) % 5 == 0 {
                    a.reserve(&dof(i), &dof(j));
                }
                if (i * j + i + j) % 13 == 0 {
                    a.add(&dof(i), &dof(j), ((i + j) as f64).cos(), 0.);
                }
                if (i + 2 * j) % 19 == 0 {
                    a.add(&dof(i), &dof(j), 0., (j as f64).sin());
                }
            }
        }
        let s = a.finish(&vec![String::new(); n]).unwrap();
        let forces = s.forces([0.02, 0.001]);
        let q: Vec<_> = (0..n)
            .map(|i| (i as f64).sin() * 10_f64.powi((i % 33) as i32 - 16))
            .collect();
        let v: Vec<_> = q.iter().rev().copied().collect();
        check_products(&s, &forces, &q, &v);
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
        check_products(&s, &s.forces([0., 0.01]), &x, &x);
        let forces = Forces::new(&s, [0., 0.5]);
        let mut tail = [[0.; 2]; 3];
        tail[0] = [1., -1.];
        for (f, d) in [
            forces.refined(&x, &x, &tail),
            forces.products::<true>(&x, &x, Some(&tail)),
        ] {
            assert_eq!(f[1], 5.);
            assert_eq!(d[1], 1.5);
        }
        let mut s = s;
        let e = f64::EPSILON;
        s.k[1] = 1. + e;
        let x = [1. - e, 0., -1.];
        assert_eq!(s.accurate_multiply(&s.k, &x)[1], -e * e);
        check_products(&s, &Forces::new(&s, [0., 0.01]), &x, &x);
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
