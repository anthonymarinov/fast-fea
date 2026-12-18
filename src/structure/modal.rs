//! Finite modes via a small, symmetric flexibility eigenproblem. In particular
//! massless rotations remain in equilibrium without artificial diagonal masses.
use super::{
    linear::{dot, scatter},
    model::Model,
};
use anyhow::{ensure, Result};
use faer::{Mat, Side};
use serde_json::{json, Value};
use std::f64::consts::TAU;

impl Model {
    pub fn modes(&self, count: usize) -> Result<Value> {
        let s = &self.system;
        let n = s.graph.ncols();
        // Columns of B = T' sqrt(M_physical), so M_reduced = B B'.
        let active: Vec<_> = self
            .map
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                let mass = self.nodes[i / 6].mass[i % 6];
                (mass > 0. && !row.is_empty()).then_some((i % 6, row, mass.sqrt()))
            })
            .collect();
        let r = active.len();
        ensure!(
            count > 0 && count <= r,
            "requested {count} modes with {r} active mass entries"
        );
        ensure!(
            r <= 1024,
            "dense modal reference limited to 1024 active mass entries"
        );
        let factor = s.factor(&s.k)?;
        let mut h = Mat::<f64>::zeros(r, r);
        // H = B' K^{-1} B. Re-solve for selected modes to bound storage.
        for (j, &(_, row, root)) in active.iter().enumerate() {
            let mut b = vec![0.; n];
            scatter(row, root, &mut b);
            let x = s.solve(&factor, &s.k, &b)?;
            for (i, &(_, t, w)) in active.iter().enumerate() {
                h[(i, j)] = dot(t, &x) * w;
                ensure!(h[(i, j)].is_finite(), "nonfinite modal flexibility");
            }
        }
        let eig = h
            .self_adjoint_eigen(Side::Lower)
            .map_err(|err| anyhow::anyhow!("modal eigensolve: {err:?}"))?;
        let mut modes = vec![];
        for j in (r - count..r).rev() {
            let mu = eig.S()[j];
            ensure!(
                mu > eig.S()[r - 1] * 1e-12,
                "only {} resolved finite modes",
                modes.len()
            );
            let mut b = vec![0.; n];
            for (i, &(_, row, root)) in active.iter().enumerate() {
                scatter(row, root * eig.U()[(i, j)] / mu, &mut b);
            }
            let q = s.solve(&factor, &s.k, &b)?;
            let kq = s.multiply(&s.k, &q);
            let mq = s.multiply(&s.m, &q);
            let norm: f64 = mq.iter().zip(&q).map(|(a, b)| a * b).sum();
            let error: f64 = kq.iter().zip(&mq).map(|(k, m)| (k * mu - m).powi(2)).sum();
            let scale: f64 = mq.iter().map(|v| v * v).sum();
            let residual = (error / scale).sqrt();
            ensure!(
                residual < 1e-7 && (norm - 1.).abs() < 1e-7,
                "mode {} failed residual or normalization check",
                modes.len() + 1
            );
            let mut participation = [0.; 3];
            for &(dir, row, root) in &active {
                if dir < 3 {
                    participation[dir] += root * root * dot(row, &q);
                }
            }
            let mass = participation.map(|x| x * x);
            ensure!(
                mass.iter().all(|v| v.is_finite()),
                "nonfinite effective mass"
            );
            modes.push(json!({"period_s":TAU*mu.sqrt(),"effective_mass":mass,
                "shape":self.nodal(&self.expand(&q))?,"relative_residual":residual}));
        }
        Ok(json!({"modes":modes}))
    }
}
