//! Reduced force corrections to the initial elastic operator. All scatter
//! indices refer to a fixed sparse graph shared by the records of a suite.
use super::{
    linear::{dot, scatter, Assembly, Row, System},
    model::{coord, lookup, Node},
};
use anyhow::{ensure, Context, Result};
use mechanics::structure::{Bilinear, SpringTrial};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpringInput {
    pub id: String,
    nodes: [String; 2],
    axis: String,
    k: f64,
    yield_moment: f64,
    b: f64,
}

pub struct Spring {
    pub id: String,
    row: Row,
    law: Bilinear,
    slots: Row,
}

/// Combine physical coordinate rows and eliminate cancellation from ties.
pub fn project<'a>(terms: impl Iterator<Item = (&'a Row, f64)>) -> Row {
    let mut sum = BTreeMap::new();
    for (row, w) in terms {
        for &(i, v) in row {
            *sum.entry(i).or_insert(0.) += v * w;
        }
    }
    sum.into_iter().filter(|p| p.1 != 0.).collect()
}

impl SpringInput {
    pub fn compile(
        self,
        ids: &HashMap<String, usize>,
        nodes: &[Node],
        map: &[Row],
        assembly: &mut Assembly,
    ) -> Result<Spring> {
        let a = lookup(ids, &self.nodes[0])?;
        let b = lookup(ids, &self.nodes[1])?;
        ensure!(
            a != b && nodes[a].xyz == nodes[b].xyz,
            "need distinct coincident joints"
        );
        let d = coord(&self.axis)?;
        ensure!(d >= 3, "expected rotational axis rx, ry or rz");
        let law = Bilinear {
            k: self.k,
            yield_moment: self.yield_moment,
            b: self.b,
        };
        ensure!(
            law.valid(),
            "invalid bilinear law, require k and yield_moment > 0, 0 <= b < 1"
        );
        let row = project([(&map[6 * b + d], 1.), (&map[6 * a + d], -1.)].into_iter());
        ensure!(!row.is_empty(), "restrained relative rotation");
        assembly.add(&row, &row, law.k, 0.);
        Ok(Spring {
            id: self.id,
            row,
            law,
            slots: vec![],
        })
    }
}

struct Chord {
    axial: Row,
    transverse: Row,
    stiffness: f64,
    normal_slots: Row,
    coupling_slots: Row,
}

#[derive(Default)]
pub struct Effects {
    chords: Vec<Chord>,
    #[cfg(feature = "cuda")]
    update_rows: std::sync::OnceLock<super::cuda::Rows>,
    pub springs: Vec<Spring>,
}

fn slots(s: &System, a: &Row, b: &Row) -> Result<Row> {
    let mut indices = vec![];
    for &(j, y) in b {
        let range = s.graph.col_range(j);
        for &(i, x) in a {
            let offset = s.graph.row_idx()[range.clone()]
                .binary_search(&i)
                .ok()
                .context("missing nonlinear scatter index")?;
            indices.push((range.start + offset, x * y));
        }
    }
    Ok(indices)
}

impl Effects {
    /// Only these CSC positions can vary within a record at a fixed step size.
    /// Compute the shared row map lazily so CPU jobs pay no setup cost.
    #[cfg(feature = "cuda")]
    pub fn update_rows(&self, s: &System) -> &super::cuda::Rows {
        self.update_rows.get_or_init(|| {
            let mut entries: Vec<_> = self
                .chords
                .iter()
                .flat_map(|c| c.normal_slots.iter().chain(&c.coupling_slots))
                .chain(self.springs.iter().flat_map(|s| &s.slots))
                .map(|&(p, _)| p)
                .collect();
            entries.sort_unstable();
            entries.dedup();
            super::cuda::Rows::new(s, entries)
        })
    }

    pub fn active(&self) -> bool {
        !self.chords.is_empty() || !self.springs.is_empty()
    }

    pub fn add_geometry(&mut self, [axial, y, z]: [Row; 3], stiffness: f64, a: &mut Assembly) {
        for transverse in [y, z] {
            if axial.is_empty() || transverse.is_empty() {
                continue;
            }
            a.reserve(&transverse, &transverse);
            a.reserve(&transverse, &axial);
            a.reserve(&axial, &transverse);
            self.chords.push(Chord {
                axial: axial.clone(),
                transverse,
                stiffness,
                normal_slots: vec![],
                coupling_slots: vec![],
            });
        }
    }

    pub fn bind(&mut self, s: &System) -> Result<()> {
        for c in &mut self.chords {
            c.normal_slots = slots(s, &c.transverse, &c.transverse)?;
            c.coupling_slots = slots(s, &c.transverse, &c.axial)?;
        }
        for spring in &mut self.springs {
            spring.slots = slots(s, &spring.row, &spring.row)?;
        }
        Ok(())
    }

    pub fn evaluate(
        &self,
        q: &[f64],
        prev: &[SpringTrial],
        internal: &mut [f64],
    ) -> Result<Vec<SpringTrial>> {
        for c in &self.chords {
            // Transverse end force N * delta / L, positive N in tension.
            let force = c.stiffness * dot(&c.axial, q) * dot(&c.transverse, q);
            scatter(&c.transverse, force, internal);
        }
        self.springs
            .iter()
            .zip(prev)
            .map(|(spring, old)| {
                let rotation = dot(&spring.row, q);
                let trial = spring.law.trial(old.state, rotation);
                ensure!(
                    trial.moment.is_finite() && trial.state.dissipated.is_finite(),
                    "nonfinite response at spring {}",
                    spring.id
                );
                scatter(
                    &spring.row,
                    trial.moment - spring.law.k * rotation,
                    internal,
                );
                Ok(trial)
            })
            .collect()
    }

    pub fn tangent(&self, q: &[f64], trials: &[SpringTrial], values: &mut [f64]) {
        for c in &self.chords {
            scatter(&c.normal_slots, c.stiffness * dot(&c.axial, q), values);
            // dN / d(axial extension) is nonzero. The consistent P-delta
            // tangent can be nonsymmetric, even for elastic sections.
            scatter(
                &c.coupling_slots,
                c.stiffness * dot(&c.transverse, q),
                values,
            );
        }
        for (spring, trial) in self.springs.iter().zip(trials) {
            scatter(&spring.slots, trial.tangent - spring.law.k, values);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::model::Input;

    #[test]
    fn projected_geometric_and_hinge_tangent_matches_force_derivative() {
        let input: Input =
            serde_json::from_str(include_str!("../../benchmarks/seismic/s1-nonlinear.json"))
                .unwrap();
        let m = input.compile().unwrap();
        let s = &m.system;
        let n = s.graph.ncols();
        let q: Vec<_> = (0..n).map(|i| 0.002 * (i as f64).sin()).collect();
        let direction: Vec<_> = (0..n).map(|i| (1.7 * i as f64).cos()).collect();
        let prev = vec![SpringTrial::default(); m.effects.springs.len()];
        let force = |h: f64| {
            let trial: Vec<_> = (0..n).map(|i| q[i] + h * direction[i]).collect();
            let mut f = vec![0.; n];
            let springs = m.effects.evaluate(&trial, &prev, &mut f).unwrap();
            (f, springs)
        };
        let mut tangent = vec![0.; s.k.len()];
        m.effects.tangent(&q, &force(0.).1, &mut tangent);
        let expected = s.multiply(&tangent, &direction);
        let (plus, minus) = (force(1e-8).0, force(-1e-8).0);
        for i in 0..n {
            let fd = (plus[i] - minus[i]) / 2e-8;
            assert!(
                (fd - expected[i]).abs() < 0.03 + 1e-8 * fd.abs(),
                "equation {i}, {fd} vs {}",
                expected[i]
            );
        }
    }
}
