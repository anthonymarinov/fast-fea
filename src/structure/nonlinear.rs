//! Reduced force corrections to the initial elastic operator. All scatter
//! indices refer to a fixed sparse graph shared by the records of a suite.
use super::{
    linear::{dot, scatter, Assembly, Row, System},
    model::{coord, lookup, Node},
};
use anyhow::{ensure, Context, Result};
use mechanics::structure::{Bilinear, Deterioration, SpringTrial};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpringInput {
    pub id: String,
    nodes: [String; 2],
    axis: String,
    k: f64,
    yield_moment: f64,
    b: f64,
    deterioration: Option<DeteriorationInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeteriorationInput {
    #[serde(default)]
    onset_rad: f64,
    capacity_rad: f64,
    residual_fraction: f64,
}

pub struct Spring {
    pub id: String,
    row: Row,
    law: Bilinear,
    pub(super) deterioration: Option<Deterioration>,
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
        let deterioration = self.deterioration.map(|d| Deterioration {
            onset_rad: d.onset_rad,
            capacity_rad: d.capacity_rad,
            residual_fraction: d.residual_fraction,
        });
        ensure!(deterioration.is_none_or(Deterioration::valid),
            "invalid deterioration, require 0 <= onset_rad < capacity_rad and 0 < residual_fraction < 1");
        let row = project([(&map[6 * b + d], 1.), (&map[6 * a + d], -1.)].into_iter());
        ensure!(!row.is_empty(), "restrained relative rotation");
        assembly.add(&row, &row, law.k, 0.);
        Ok(Spring {
            id: self.id,
            row,
            law,
            deterioration,
            slots: vec![],
        })
    }
}

// Ranges refer to packed coefficient arrays on the compiled model. This
// keeps each pass over thousands of members sequential, in assembly order.
struct Chord {
    axial: Range<usize>,
    transverse: Range<usize>,
    stiffness: f64,
    normal_slots: Range<usize>,
    coupling_slots: Range<usize>,
}

#[derive(Default)]
pub struct Effects {
    chords: Vec<Chord>,
    kinematics: Row,
    geometric_slots: Row,
    update_rows: std::sync::OnceLock<super::condensed::Rows>,
    pub springs: Vec<Spring>,
}

fn slots(
    s: &System,
    a: &[(usize, f64)],
    b: &[(usize, f64)],
    indices: &mut Row,
) -> Result<Range<usize>> {
    let start = indices.len();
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
    Ok(start..indices.len())
}

#[cfg(feature = "cuda")]
type Term<'a> = (&'a [(usize, f64)], &'a [(usize, f64)], [f64; 3]);

impl Effects {
    /// Only these CSC positions can vary within a record at a fixed step size.
    /// Compute the shared row map lazily so other solvers pay no setup cost.
    pub fn update_rows(&self, s: &System) -> &super::condensed::Rows {
        self.update_rows.get_or_init(|| {
            let mut entries: Vec<_> = self
                .geometric_slots
                .iter()
                .chain(self.springs.iter().flat_map(|s| &s.slots))
                .map(|&(p, _)| p)
                .collect();
            entries.sort_unstable();
            entries.dedup();
            super::condensed::Rows::new(s, entries)
        })
    }

    /// Ordered (axial, scatter, law) rows. A chord uses the first coefficient
    /// for EA/L². A spring has no axial row and uses all three coefficients.
    #[cfg(feature = "cuda")]
    pub(super) fn terms(&self) -> impl Iterator<Item = Term<'_>> {
        self.chords
            .iter()
            .map(|c| {
                (
                    &self.kinematics[c.axial.clone()],
                    &self.kinematics[c.transverse.clone()],
                    [c.stiffness, 0., 0.],
                )
            })
            .chain(
                self.springs
                    .iter()
                    .map(|s| (&[][..], &s.row[..], [s.law.k, s.law.yield_moment, s.law.b])),
            )
    }

    pub fn active(&self) -> bool {
        !self.chords.is_empty() || !self.springs.is_empty()
    }

    pub fn add_geometry(&mut self, [axial, y, z]: [Row; 3], stiffness: f64, a: &mut Assembly) {
        if axial.is_empty() || (y.is_empty() && z.is_empty()) {
            return;
        }
        let start = self.kinematics.len();
        self.kinematics.extend_from_slice(&axial);
        let axis = start..self.kinematics.len();
        for transverse in [y, z] {
            if transverse.is_empty() {
                continue;
            }
            a.reserve(&transverse, &transverse);
            a.reserve(&transverse, &axial);
            a.reserve(&axial, &transverse);
            let start = self.kinematics.len();
            self.kinematics.extend(transverse);
            self.chords.push(Chord {
                axial: axis.clone(),
                transverse: start..self.kinematics.len(),
                stiffness,
                normal_slots: 0..0,
                coupling_slots: 0..0,
            });
        }
    }

    pub fn bind(&mut self, s: &System) -> Result<()> {
        self.geometric_slots.clear();
        for c in &mut self.chords {
            let transverse = &self.kinematics[c.transverse.clone()];
            let axial = &self.kinematics[c.axial.clone()];
            c.normal_slots = slots(s, transverse, transverse, &mut self.geometric_slots)?;
            c.coupling_slots = slots(s, transverse, axial, &mut self.geometric_slots)?;
        }
        for spring in &mut self.springs {
            spring.slots.clear();
            slots(s, &spring.row, &spring.row, &mut spring.slots)?;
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
            let transverse = &self.kinematics[c.transverse.clone()];
            let force =
                c.stiffness * dot(&self.kinematics[c.axial.clone()], q) * dot(transverse, q);
            scatter(transverse, force, internal);
        }
        self.springs
            .iter()
            .zip(prev)
            .map(|(spring, old)| {
                let rotation = dot(&spring.row, q);
                let trial = match spring.deterioration {
                    Some(d) => d.trial(spring.law, old.state, rotation),
                    None => spring.law.trial(old.state, rotation),
                };
                ensure!(
                    trial.moment.is_finite()
                        && trial.tangent.is_finite()
                        && trial.state.dissipated.is_finite()
                        && trial.state.cumulative.is_finite(),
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
            scatter(
                &self.geometric_slots[c.normal_slots.clone()],
                c.stiffness * dot(&self.kinematics[c.axial.clone()], q),
                values,
            );
            // dN / d(axial extension) is nonzero. The consistent P-delta
            // tangent can be nonsymmetric, even for elastic sections.
            scatter(
                &self.geometric_slots[c.coupling_slots.clone()],
                c.stiffness * dot(&self.kinematics[c.transverse.clone()], q),
                values,
            );
        }
        self.material_tangent(trials, values);
    }

    // Only N(gravity)/L times the transverse shape product belongs in
    // the symmetric anchor. Axial coupling is in the full tangent only.
    pub fn initial_stress(&self, gravity: &[f64], values: &mut [f64]) {
        for c in &self.chords {
            scatter(
                &self.geometric_slots[c.normal_slots.clone()],
                c.stiffness * dot(&self.kinematics[c.axial.clone()], gravity),
                values,
            );
        }
    }

    pub fn material_tangent(&self, trials: &[SpringTrial], values: &mut [f64]) {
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
    fn packed_chords_preserve_both_axes_and_overlapping_nonsymmetric_entries() {
        let unit = |i| vec![(i, 1.)];
        let mut a = Assembly::default();
        let mut effects = Effects::default();
        for i in 0..3 {
            a.add(&unit(i), &unit(i), 1., 0.);
        }
        effects.add_geometry([unit(0), unit(1), unit(2)], 4., &mut a);
        effects.add_geometry([vec![], unit(0), unit(1)], 10., &mut a);
        effects.add_geometry([unit(1), vec![], vec![(0, 1.), (2, -1.)]], 2., &mut a);
        let s = a.finish(&["x".into(), "y".into(), "z".into()]).unwrap();
        effects.bind(&s).unwrap();
        let q = [2., 3., -1.];
        let mut f = [0.; 3];
        effects.evaluate(&q, &[], &mut f).unwrap();
        // F = (2y(x-z), 4xy, 4xz - 2y(x-z)). Check every column of dF/dq.
        assert_eq!(f, [18., 24., -26.]);
        let mut k = vec![0.; s.k.len()];
        effects.tangent(&q, &[], &mut k);
        assert_eq!(s.multiply(&k, &[1., 0., 0.]), [6., 12., -10.]);
        assert_eq!(s.multiply(&k, &[0., 1., 0.]), [6., 8., -6.]);
        assert_eq!(s.multiply(&k, &[0., 0., 1.]), [-6., 0., 14.]);
    }

    #[test]
    fn projected_geometric_and_hinge_tangent_matches_force_derivative() {
        for cyclic in [false, true] {
            let input: Input =
                serde_json::from_str(include_str!("../../benchmarks/seismic/s1-nonlinear.json"))
                    .unwrap();
            let mut m = input.compile().unwrap();
            if cyclic {
                for spring in &mut m.effects.springs {
                    spring.deterioration = Some(Deterioration {
                        onset_rad: 0.,
                        capacity_rad: 0.01,
                        residual_fraction: 0.28,
                    });
                }
            }
            check_derivative(&m);
        }
    }

    fn check_derivative(m: &crate::structure::Model) {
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
