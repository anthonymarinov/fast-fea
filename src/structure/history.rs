//! Uniform two-component excitation in relative coordinates. All integrations
//! start from equilibrated gravity with zero relative velocity and acceleration.
use super::{
    linear::{dot, scatter, System},
    model::{lookup, Model, Nodal, Six},
};
use anyhow::{ensure, Context, Result};
use faer::sparse::linalg::solvers::Lu;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    dt_s: f64,
    ground_xy_m_s2: Vec<[f64; 2]>,
    #[serde(default = "unit_scale")]
    scale_xy: [f64; 2],
    #[serde(default)]
    gravity: Nodal,
    #[serde(default)]
    rayleigh: [f64; 2],
    #[serde(default = "one")]
    subdivisions: u32,
    watch: Vec<String>,
    #[serde(default)]
    drifts: Vec<[String; 2]>,
}

fn one() -> u32 {
    1
}
fn unit_scale() -> [f64; 2] {
    [1.; 2]
}

struct State {
    q: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    load: Vec<f64>,
    internal: Vec<f64>,
    viscous: Vec<f64>,
}

struct Integrator<'a> {
    s: &'a System,
    damping: Vec<f64>,
    gravity: Vec<f64>,
    influence: [Vec<f64>; 2],
    effective: Vec<f64>,
    factor: Lu<usize, f64>,
    h: f64,
}

impl<'a> Integrator<'a> {
    fn new(model: &'a Model, input: &Input) -> Result<(Self, State)> {
        let s = &model.system;
        let n = s.graph.ncols();
        let gravity = model.reduce(&model.load(&input.gravity)?);
        let q = s.solve(&s.factor(&s.k)?, &s.k, &gravity)?;
        let state = State {
            internal: s.multiply(&s.k, &q),
            q,
            v: vec![0.; n],
            a: vec![0.; n],
            load: gravity.clone(),
            viscous: vec![0.; n],
        };
        // Reduce physical inertia loads, preserving torques from eccentric masses.
        let influence = std::array::from_fn(|d| {
            let mut f = vec![0.; n];
            for (i, node) in model.nodes.iter().enumerate() {
                scatter(&model.map[i * 6 + d], node.mass[d], &mut f);
            }
            f
        });
        let h = input.dt_s / f64::from(input.subdivisions);
        let [alpha, eta] = input.rayleigh;
        let damping: Vec<_> =
            s.k.iter()
                .zip(&s.m)
                .map(|(k, m)| alpha * m + eta * k)
                .collect();
        let effective: Vec<_> = (0..s.k.len())
            .map(|i| s.k[i] + 2. / h * damping[i] + 4. / (h * h) * s.m[i])
            .collect();
        let factor = s.factor(&effective)?;
        Ok((
            Self {
                s,
                damping,
                gravity,
                influence,
                effective,
                factor,
                h,
            },
            state,
        ))
    }

    fn advance(&self, prev: &State, ground: [f64; 2]) -> Result<State> {
        let h = self.h;
        let n = prev.q.len();
        let load: Vec<_> = (0..n)
            .map(|i| {
                self.gravity[i]
                    - self.influence[0][i] * ground[0]
                    - self.influence[1][i] * ground[1]
            })
            .collect();
        // Average acceleration Newmark. Solve for the correction to the
        // predictor to avoid subtracting two large displacements to recover a.
        let mut q: Vec<_> = (0..n)
            .map(|i| prev.q[i] + h * prev.v[i] + 0.25 * h * h * prev.a[i])
            .collect();
        let mut v: Vec<_> = (0..n).map(|i| prev.v[i] + 0.5 * h * prev.a[i]).collect();
        let kq = self.s.multiply(&self.s.k, &q);
        let cv = self.s.multiply(&self.damping, &v);
        let rhs: Vec<_> = (0..n).map(|i| load[i] - kq[i] - cv[i]).collect();
        let correction = self.s.solve(&self.factor, &self.effective, &rhs)?;
        let mut a = vec![0.; n];
        for i in 0..n {
            q[i] += correction[i];
            a[i] = 4. / (h * h) * correction[i];
            v[i] += 0.5 * h * a[i];
        }
        let internal = self.s.multiply(&self.s.k, &q);
        let viscous = self.s.multiply(&self.damping, &v);
        let inertia = self.s.multiply(&self.s.m, &a);
        for i in 0..n {
            let r = load[i] - internal[i] - viscous[i] - inertia[i];
            let scale = load[i].abs() + internal[i].abs() + viscous[i].abs() + inertia[i].abs();
            ensure!(
                r.is_finite() && r.abs() <= 1e-7 + 1e-9 * scale,
                "unbalanced equation {i}, residual {r}"
            );
        }
        Ok(State {
            q,
            v,
            a,
            load,
            internal,
            viscous,
        })
    }
}

#[derive(Default, Serialize, Clone)]
struct Energy {
    input_j: f64,
    damping_j: f64,
    kinetic_j: f64,
    internal_work_j: f64,
    balance_j: f64,
}

impl Energy {
    fn accept(&mut self, s: &System, prev: &State, next: &State) -> Result<()> {
        for i in 0..next.q.len() {
            let du = (next.q[i] - prev.q[i]) * 0.5;
            self.input_j += du * (prev.load[i] + next.load[i]);
            self.damping_j += du * (prev.viscous[i] + next.viscous[i]);
            self.internal_work_j += du * (prev.internal[i] + next.internal[i]);
        }
        let mv = s.multiply(&s.m, &next.v);
        self.kinetic_j = 0.5 * mv.iter().zip(&next.v).map(|(a, b)| a * b).sum::<f64>();
        self.balance_j = self.input_j - self.internal_work_j - self.damping_j - self.kinetic_j;
        ensure!(self.balance_j.is_finite(), "nonfinite energy");
        Ok(())
    }
}

#[derive(Default, Serialize)]
struct Joint {
    #[serde(skip)]
    index: usize,
    u: Vec<Six>,
    absolute_xy_m_s2: Vec<[f64; 2]>,
}

#[derive(Default, Serialize)]
struct Peak {
    value: f64,
    time_s: f64,
}

#[derive(Serialize)]
struct Drift {
    nodes: [String; 2],
    #[serde(skip)]
    indices: [usize; 2],
    #[serde(skip)]
    height: f64,
    xy: Vec<[f64; 2]>,
    peak: [Peak; 2],
}

#[derive(Default, Serialize)]
struct Report {
    time_s: Vec<f64>,
    joints: BTreeMap<String, Joint>,
    drifts: Vec<Drift>,
    energy: Vec<Energy>,
}

impl Report {
    fn new(model: &Model, input: &Input) -> Result<Self> {
        let mut out = Self::default();
        ensure!(!input.watch.is_empty(), "empty history watch list");
        for id in &input.watch {
            let index = lookup(&model.ids, id)?;
            let joint = Joint {
                index,
                ..Default::default()
            };
            ensure!(
                out.joints.insert(id.clone(), joint).is_none(),
                "duplicate watch joint {id}"
            );
        }
        for [base, top] in &input.drifts {
            let i = lookup(&model.ids, base)?;
            let j = lookup(&model.ids, top)?;
            let a = model.nodes[i].xyz;
            let b = model.nodes[j].xyz;
            let height = b[2] - a[2];
            ensure!(
                height > 0. && height.is_finite() && a[..2] == b[..2],
                "drift requires vertically aligned joints, bottom first: {base}, {top}"
            );
            out.drifts.push(Drift {
                nodes: [base.clone(), top.clone()],
                indices: [i, j],
                height,
                xy: vec![],
                peak: Default::default(),
            });
        }
        Ok(out)
    }

    fn sample(
        &mut self,
        model: &Model,
        state: &State,
        t: f64,
        ground: [f64; 2],
        emit: bool,
    ) -> Result<()> {
        let u = |i: usize, d: usize| dot(&model.map[6 * i + d], &state.q);
        for drift in &mut self.drifts {
            let [a, b] = drift.indices;
            let xy = std::array::from_fn(|d| (u(b, d) - u(a, d)) / drift.height);
            for (peak, value) in drift.peak.iter_mut().zip(xy) {
                ensure!(value.is_finite(), "nonfinite drift");
                if value.abs() > peak.value.abs() {
                    *peak = Peak { value, time_s: t };
                }
            }
            if emit {
                drift.xy.push(xy);
            }
        }
        if emit {
            self.time_s.push(t);
            for j in self.joints.values_mut() {
                let disp: Six = std::array::from_fn(|d| u(j.index, d));
                let acc: [f64; 2] =
                    std::array::from_fn(|d| dot(&model.map[6 * j.index + d], &state.a) + ground[d]);
                ensure!(
                    disp.iter().chain(&acc).all(|x| x.is_finite()),
                    "nonfinite history"
                );
                j.u.push(disp);
                j.absolute_xy_m_s2.push(acc);
            }
        }
        Ok(())
    }
}

impl Input {
    pub fn run(&self, model: &Model) -> Result<Value> {
        ensure!(
            self.ground_xy_m_s2.len() >= 2 && self.ground_xy_m_s2[0] == [0.; 2],
            "expected at least two paired samples starting at zero"
        );
        ensure!(
            self.dt_s > 0.
                && (self.dt_s * self.ground_xy_m_s2.len() as f64).is_finite()
                && (1..=4096).contains(&self.subdivisions),
            "invalid dt_s or subdivisions"
        );
        ensure!(
            self.rayleigh.iter().all(|x| *x >= 0.),
            "negative Rayleigh coefficient"
        );
        let mut report = Report::new(model, self)?;
        let (solver, mut state) = Integrator::new(model, self)?;
        let mut energy = Energy::default();
        report.sample(model, &state, 0., [0.; 2], true)?;
        report.energy.push(Energy::default());
        for (i, pair) in self.ground_xy_m_s2.windows(2).enumerate() {
            for j in 1..=self.subdivisions {
                let f = f64::from(j) / f64::from(self.subdivisions);
                let t = (i as f64 + f) * self.dt_s;
                let ground = std::array::from_fn(|d| {
                    ((1. - f) * pair[0][d] + f * pair[1][d]) * self.scale_xy[d]
                });
                let next = solver
                    .advance(&state, ground)
                    .with_context(|| format!("history step ending at {t} s"))?;
                energy.accept(&model.system, &state, &next)?;
                report.sample(model, &next, t, ground, j == self.subdivisions)?;
                state = next;
            }
            report.energy.push(energy.clone());
        }
        let steps = (report.time_s.len() - 1) * self.subdivisions as usize;
        Ok(json!({"history":report,"steps":steps,"dynamic_factorizations":1}))
    }
}
