//! Persist the converged state and the remaining part of a bisected step.
//! Numeric factors and projected DOF lookups are always reconstructed.
use super::*;
use mechanics::structure::SpringState;
use serde::{Deserializer, Serializer};

pub(super) mod springs {
    use super::*;

    pub fn serialize<S: Serializer>(trials: &[SpringTrial], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(trials.iter().map(|t| {
            [
                t.rotation,
                t.moment,
                t.tangent,
                t.state.plastic,
                t.state.dissipated,
                t.state.cumulative,
            ]
        }))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<SpringTrial>, D::Error> {
        Vec::<Vec<f64>>::deserialize(d)?
            .into_iter()
            .map(|row| {
                // Checkpoints predating deterioration have five components.
                let [rotation, moment, tangent, plastic, dissipated, rest @ ..] = row.as_slice()
                else {
                    return Err(serde::de::Error::custom("incomplete spring state"));
                };
                let cumulative = match rest {
                    [] => 0.,
                    [z] if *z >= 0. => *z,
                    _ => return Err(serde::de::Error::custom("invalid spring state")),
                };
                Ok(SpringTrial {
                    rotation: *rotation,
                    moment: *moment,
                    tangent: *tangent,
                    state: SpringState {
                        plastic: *plastic,
                        dissipated: *dissipated,
                        cumulative,
                    },
                })
            })
            .collect()
    }
}

/// Position within the next nominal substep, as an exact dyadic fraction.
#[derive(Default, Clone, Copy, Serialize, Deserialize)]
pub(super) struct Span {
    pub part: u32,
    pub depth: u32,
}

impl Span {
    pub fn bounds(self) -> (f64, f64) {
        let scale = f64::from(1u32 << self.depth);
        (
            f64::from(self.part) / scale,
            f64::from(self.part + 1) / scale,
        )
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Progress {
    pub state: State,
    pub report: Report,
    pub energy: Energy,
    pub accepted: Vec<Step>,
    pub rejected: Vec<Value>,
    pub subdivision: u32,
    pub pending: Vec<Span>,
    pub factorizations: usize,
}

impl Progress {
    pub fn new(state: State, mut report: Report, model: &Model) -> Result<Self> {
        report.sample(model, &state, 0., [0.; 2], true)?;
        report.energy.push(Energy::default());
        Ok(Self {
            state,
            report,
            energy: Energy::default(),
            accepted: vec![],
            rejected: vec![],
            subdivision: 0,
            pending: vec![],
            factorizations: 0,
        })
    }

    // Serialized histories contain public data only. Rebind output channels to
    // the freshly compiled model after the input and payload hashes pass.
    pub fn bind(&mut self, model: &Model, input: &Input, layout: Report) -> Result<()> {
        let n = model.system.graph.ncols();
        let state = &self.state;
        ensure!(
            [
                &state.q,
                &state.v,
                &state.a,
                &state.load,
                &state.internal,
                &state.viscous
            ]
            .iter()
            .all(|v| v.len() == n)
                && state.springs.len() == model.effects.springs.len(),
            "checkpoint state dimensions differ"
        );
        let r = &mut self.report;
        let m = r.time_s.len();
        ensure!(
            (1..=input.ground_xy_m_s2.len()).contains(&m)
                && r.energy.len() == m
                && r.time_s
                    .iter()
                    .enumerate()
                    .all(|(i, t)| *t == i as f64 * input.dt_s),
            "checkpoint reporting grid mismatch"
        );
        ensure!(
            self.subdivision < input.subdivisions
                && self
                    .pending
                    .iter()
                    .all(|span| span.depth <= input.max_cutbacks && span.part < (1 << span.depth)),
            "invalid checkpoint cursor"
        );
        let fraction = self.pending.last().map_or(0., |s| s.bounds().0);
        let expected = ((m - 1) as f64
            + (f64::from(self.subdivision) + fraction) / f64::from(input.subdivisions))
            * input.dt_s;
        ensure!(
            self.accepted.last().map_or(0., |step| step.time_s) == expected,
            "checkpoint time disagrees with accepted steps"
        );
        ensure!(
            r.joints.keys().eq(layout.joints.keys())
                && r.springs.keys().eq(layout.springs.keys())
                && r.story_shears.keys().eq(layout.story_shears.keys())
                && r.drifts.len() == layout.drifts.len(),
            "checkpoint channel mismatch"
        );
        for (key, j) in &mut r.joints {
            j.index = layout.joints[key].index;
            ensure!(
                j.u.len() == m && j.absolute_xy_m_s2.len() == m,
                "invalid joint history"
            );
        }
        for (key, s) in &mut r.story_shears {
            s.members.clone_from(&layout.story_shears[key].members);
            ensure!(s.xy_n.len() == m, "invalid story history");
        }
        for (drift, expected) in r.drifts.iter_mut().zip(layout.drifts) {
            ensure!(
                drift.nodes == expected.nodes && drift.xy.len() == m,
                "invalid drift history"
            );
            drift.indices = expected.indices;
            drift.height = expected.height;
        }
        for (spring, t) in model.effects.springs.iter().zip(&state.springs) {
            let s = &r.springs[&spring.id];
            ensure!(
                match (&s.cumulative_plastic_rad, spring.deterioration) {
                    (None, None) => t.state.cumulative == 0.,
                    (Some(z), Some(_)) =>
                        z.len() == m
                            && z.windows(2).all(|a| a[0] <= a[1])
                            && z[m - 1] <= t.state.cumulative
                            && (t.state.dissipated == 0. || t.state.cumulative > 0.),
                    _ => false,
                },
                "invalid cumulative plastic rotation"
            );
            ensure!(
                s.rotation_rad.len() == m && s.moment_nm.len() == m && s.dissipated_j.len() == m,
                "invalid spring history"
            );
        }
        Ok(())
    }
}
