use anyhow::{ensure, Result};
use clap::{Args, ValueEnum};
use mechanics::{
    dynamics::{Element, Node, Step, Totals},
    Case, Grid, V,
};
use rayon::prelude::*;
use serde::Serialize;
use std::{path::PathBuf, time::Instant};

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Ramp {
    Smooth,
    Linear,
}

#[derive(Args, Default)]
pub struct Options {
    /// Physical end time (default 1, or steps times dt).
    #[arg(long)]
    pub duration: Option<f64>,
    /// Maximum explicit time step. With --steps, sets the exact time step.
    #[arg(long)]
    pub dt: Option<f64>,
    /// Mass per reference volume (default 1).
    #[arg(long)]
    pub density: Option<f64>,
    /// Compression/twist loading curve (default smooth).
    #[arg(long, value_enum)]
    pub ramp: Option<Ramp>,
    /// Time to reach the final displacement, then hold (smooth ramps only).
    #[arg(long)]
    pub ramp_time: Option<f64>,
    /// Record every Nth time step, always including initial and final states.
    #[arg(long)]
    pub sample_every: Option<usize>,
    /// Write final integer-time nodal velocities in the same order as --field.
    #[arg(long)]
    pub velocity_field: Option<PathBuf>,
}

impl Options {
    pub fn is_set(&self) -> bool {
        self.duration.is_some()
            || self.dt.is_some()
            || self.density.is_some()
            || self.ramp.is_some()
            || self.ramp_time.is_some()
            || self.sample_every.is_some()
            || self.velocity_field.is_some()
    }
}

#[derive(Serialize)]
pub struct Plan {
    pub density: f64,
    steps: usize,
    duration: f64,
    dt: f64,
    reference_dt_limit: f64,
    ramp: Option<Ramp>,
    ramp_time: f64,
    sample_every: usize,
}

#[derive(Default)]
struct Drive {
    position: f64,
    rate: f64,
    acceleration: f64,
}

impl Plan {
    pub fn new(g: Grid, steps: Option<usize>, options: &Options) -> Result<Self> {
        ensure!(
            !matches!(g.case, Case::Manufactured),
            "manufactured is an equilibrium case"
        );
        let density = options.density.unwrap_or(1.);
        ensure!(
            density.is_finite() && density > 0.,
            "density must be finite and positive"
        );
        let speed = ((g.bulk + 4. * g.mu / 3.) / density).sqrt();
        let reference_dt_limit = 0.35 / (g.n as f64 * speed);
        ensure!(
            reference_dt_limit.is_finite() && reference_dt_limit > 0.,
            "invalid wave speed"
        );
        let max_dt = options.dt.unwrap_or(reference_dt_limit);
        ensure!(
            max_dt.is_finite() && max_dt > 0.,
            "dt must be finite and positive"
        );
        ensure!(steps != Some(0), "steps must be positive");
        let duration = match (options.duration, steps, options.dt) {
            (Some(_), Some(_), Some(_)) => {
                anyhow::bail!("specify at most two of --duration, --dt and --steps")
            }
            (None, Some(n), Some(dt)) => n as f64 * dt,
            (end, _, _) => end.unwrap_or(1.),
        };
        ensure!(
            duration.is_finite() && duration > 0.,
            "duration must be finite and positive"
        );
        let steps = steps.unwrap_or_else(|| (duration / max_dt).ceil() as usize);
        ensure!(
            steps > 0 && steps as u64 <= 1u64 << 53,
            "time step count out of range"
        );
        let dt = duration / steps as f64;
        ensure!(dt > 0. && dt <= reference_dt_limit * (1. + 1e-12),
            "dt {dt:e} exceeds the reference stability limit {reference_dt_limit:e}, increase --steps");
        let ramp = match g.case {
            Case::Vibration => None,
            Case::Patch => Some(Ramp::Linear),
            _ => Some(options.ramp.unwrap_or(Ramp::Smooth)),
        };
        if matches!(g.case, Case::Patch | Case::Vibration) {
            ensure!(
                options.ramp.is_none(),
                "--ramp applies to compression and twist"
            );
        }
        ensure!(
            options.ramp_time.is_none() || matches!(ramp, Some(Ramp::Smooth)),
            "--ramp-time requires a smooth loading curve"
        );
        let ramp_time = options.ramp_time.unwrap_or(duration);
        ensure!(
            ramp_time > 0. && ramp_time <= duration,
            "ramp-time must be in (0, duration]"
        );
        let sample_every = options.sample_every.unwrap_or(steps.div_ceil(100));
        ensure!(sample_every > 0, "sample-every must be positive");
        Ok(Self {
            density,
            steps,
            duration,
            dt,
            reference_dt_limit,
            ramp,
            ramp_time,
            sample_every,
        })
    }

    fn time(&self, i: usize) -> f64 {
        if i == self.steps {
            self.duration
        } else {
            i as f64 * self.dt
        }
    }

    fn drive(&self, i: usize) -> Drive {
        let t = self.ramp_time;
        let x = (self.time(i) / t).min(1.);
        match self.ramp {
            None => Drive::default(),
            Some(Ramp::Linear) => Drive {
                position: x,
                rate: 1. / t,
                acceleration: 0.,
            },
            Some(Ramp::Smooth) => Drive {
                position: x * x * x * (10. + x * (6. * x - 15.)),
                rate: 30. * x * x * (1. - x) * (1. - x) / t,
                acceleration: 60. * x * (1. - x) * (1. - 2. * x) / (t * t),
            },
        }
    }

    pub fn initial_rate(&self) -> f64 {
        self.drive(0).rate
    }

    fn step(&self, i: usize) -> Step {
        let current = self.drive(i);
        let next = self.drive((i + 1).min(self.steps)).position;
        Step {
            dt: self.dt,
            next,
            increment_in: current.position - self.drive(i.saturating_sub(1)).position,
            increment_out: next - current.position,
            rate: current.rate,
            acceleration: current.acceleration,
            initial_rate: self.initial_rate(),
            first: u32::from(i == 0),
            last: u32::from(i == self.steps),
            sample: u32::from(i.is_multiple_of(self.sample_every) || i == self.steps),
        }
    }
}

pub trait Dynamics {
    fn advance(&mut self, step: Step) -> Result<Option<Totals>>;
    fn fields(self) -> Result<(Vec<V>, Vec<V>)>;
}

pub struct Cpu {
    grid: Grid,
    u: Vec<V>,
    nodes: Vec<Node>,
    elements: Vec<Element>,
}

impl Cpu {
    pub fn new(grid: Grid, plan: &Plan) -> Self {
        let rate = plan.initial_rate();
        let (u, nodes) = (0..grid.nodes())
            .into_par_iter()
            .map(|i| grid.initial(i, plan.density, rate))
            .unzip();
        Self {
            grid,
            u,
            nodes,
            elements: vec![Element::default(); grid.elements()],
        }
    }
}

impl Dynamics for Cpu {
    fn advance(&mut self, step: Step) -> Result<Option<Totals>> {
        let grid = self.grid;
        self.elements
            .par_iter_mut()
            .enumerate()
            .for_each(|(e, element)| {
                grid.update_element(e, &self.u, element, step.first != 0);
            });
        let updates = self
            .u
            .par_iter_mut()
            .zip(&mut self.nodes)
            .enumerate()
            .map(|(i, (u, node))| grid.advance_node(i, u, node, &self.elements, step));
        if step.sample != 0 {
            Ok(Some(updates.reduce(|| Totals::EMPTY, Totals::combine)))
        } else {
            updates.for_each(drop);
            Ok(None)
        }
    }

    fn fields(self) -> Result<(Vec<V>, Vec<V>)> {
        Ok((
            self.u,
            self.nodes.into_iter().map(|node| node.velocity).collect(),
        ))
    }
}

#[derive(Serialize)]
struct Frame {
    step: usize,
    time: f64,
    strain_energy: f64,
    kinetic_energy: f64,
    external_work: f64,
    energy_balance: f64,
    min_j: f64,
    reaction: [f64; 3],
    torque_x: f64,
    probe_u: [f64; 3],
    probe_v: [f64; 3],
}

#[derive(Serialize)]
pub struct Report {
    analysis: &'static str,
    backend: &'static str,
    threads: usize,
    case: String,
    n: u32,
    dofs: usize,
    elements: usize,
    load: f64,
    mu: f64,
    bulk: f64,
    #[serde(flatten)]
    plan: Plan,
    probe_node: usize,
    history: Vec<Frame>,
    setup_s: f64,
    solve_s: f64,
}

pub struct Solution {
    pub report: Report,
    pub u: Vec<V>,
    pub v: Vec<V>,
}

pub fn solve(
    mut backend: impl Dynamics,
    g: Grid,
    plan: Plan,
    name: &'static str,
    threads: usize,
    setup_s: f64,
) -> Result<Solution> {
    let start = Instant::now();
    let mut history = Vec::new();
    let mut initial_energy = 0.;
    for i in 0..=plan.steps {
        let Some(t) = backend.advance(plan.step(i))? else {
            continue;
        };
        ensure!(
            t.min_j.is_finite() && t.min_j > 0.,
            "invalid element Jacobian at or before step {i}, reduce the load or dt"
        );
        let total = t.strain + t.kinetic;
        if i == 0 {
            initial_energy = total;
        }
        let balance = total - initial_energy - t.work;
        ensure!(
            balance.is_finite()
                && t.torque_x.is_finite()
                && t.reaction
                    .0
                    .iter()
                    .chain(&t.probe_u.0)
                    .chain(&t.probe_v.0)
                    .all(|x| x.is_finite()),
            "nonfinite state at step {i}"
        );
        history.push(Frame {
            step: i,
            time: plan.time(i),
            strain_energy: t.strain,
            kinetic_energy: t.kinetic,
            external_work: t.work,
            energy_balance: balance,
            min_j: t.min_j,
            reaction: t.reaction.0,
            torque_x: t.torque_x,
            probe_u: t.probe_u.0,
            probe_v: t.probe_v.0,
        });
    }
    let (u, v) = backend.fields()?;
    let report = Report {
        analysis: "transient",
        backend: name,
        threads,
        case: format!("{:?}", g.case).to_lowercase(),
        n: g.n,
        dofs: 3 * g.nodes(),
        elements: g.elements(),
        load: g.load,
        mu: g.mu,
        bulk: g.bulk,
        plan,
        probe_node: g.probe(),
        history,
        setup_s,
        solve_s: start.elapsed().as_secs_f64(),
    };
    Ok(Solution { report, u, v })
}
