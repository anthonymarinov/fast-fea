//! Uniform two-component excitation in relative coordinates. All integrations
//! start from equilibrated gravity with zero relative velocity and acceleration.
mod restart;
use super::{
    checkpoint::Checkpoint,
    condensed::Condensed,
    linear::{dot, scatter, Factor, Forces, Sum, System},
    model::{lookup, Model, Nodal, ShearMember, Six},
};
use anyhow::{ensure, Context, Result};
use mechanics::structure::{add_correction, SpringTrial};
use restart::{Progress, Span};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::BTreeMap, time::Instant};

#[derive(Copy, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Newton {
    #[default]
    Full,
    Modified,
    /// Freeze the symmetric initial-stress stiffness at equilibrated gravity.
    /// Update the hinge tangent on each branch change.
    InitialStress,
}

#[derive(Default, Serialize)]
struct Profile {
    gravity_s: f64,
    gravity_wait_s: f64,
    gravity_plan_s: f64,
    #[cfg(feature = "cuda")]
    #[serde(skip_serializing_if = "Option::is_none")]
    cuda_setup: Option<super::cuda::Setup>,
    residual_s: f64,
    /// Subsets of residual_s. Compensated evaluations are included in force_s.
    force_s: f64,
    compensated_force_s: f64,
    nonlinear_s: f64,
    residual_evaluations: usize,
    initial_stress_fallbacks: usize,
    compensated_evaluations: usize,
    refined_evaluations: usize,
    #[cfg(feature = "cuda")]
    early_launch_s: f64,
    assemble_s: f64,
    factor_s: f64,
    solve_check_s: f64,
    /// Subset of solve_check_s spent checking the original sparse equations.
    #[serde(default)]
    linear_check_s: f64,
    recover_s: f64,
}

#[derive(Default, Copy, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum LinearSolver {
    #[default]
    Sparse,
    Dense,
    Condensed,
    ElasticCondensed,
    #[cfg(feature = "cuda")]
    #[serde(skip_deserializing)]
    CudaDense,
    #[cfg(feature = "cuda")]
    #[serde(skip_deserializing)]
    CudaCondensed,
    #[cfg(feature = "cuda")]
    #[serde(skip_deserializing)]
    CudaSparse,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    #[serde(default)]
    pub(super) linear_solver: Option<LinearSolver>,
    #[serde(default = "default_rtol")]
    equilibrium_rtol: f64,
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
    #[serde(default = "default_limit")]
    #[serde(skip_serializing)]
    pub(super) max_iterations: u32,
    #[serde(default)]
    #[serde(skip_serializing)]
    pub(super) max_cutbacks: u32,
    #[serde(default)]
    newton: Newton,
    #[serde(default)]
    profile: bool,
    watch: Vec<String>,
    #[serde(default)]
    drifts: Vec<[String; 2]>,
    #[serde(default)]
    residual_window_s: Option<[f64; 2]>,
    #[serde(default)]
    story_cuts: BTreeMap<String, Vec<String>>,
}

fn default_rtol() -> f64 {
    1e-10
}
fn default_limit() -> u32 {
    20
}
fn one() -> u32 {
    1
}
fn unit_scale() -> [f64; 2] {
    [1.; 2]
}

/// One verified starting point per model. Its state is never advanced in
/// place. Every record owns a deep copy, including the entire hinge history.
pub(super) struct Gravity {
    load: Vec<f64>,
    rayleigh: [f64; 2],
    rtol: f64,
    solver: LinearSolver,
    state: State,
}

#[derive(Clone, Serialize, Deserialize)]
struct State {
    q: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    load: Vec<f64>,
    internal: Vec<f64>,
    viscous: Vec<f64>,
    #[serde(with = "restart::springs")]
    springs: Vec<SpringTrial>,
}

/// A worker only sees cases from a single compiled model. On a failed
/// record its device buffers are dropped with the integrator.
#[derive(Default)]
pub(super) struct Worker {
    #[cfg(feature = "cuda")]
    gpu: Option<Box<super::cuda::Lu>>,
}

pub(super) const LARGE_FRAME: usize = 16_384;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Precision {
    Ordinary,
    Compensated,
    Refined,
}

pub(super) struct Iterate<'a> {
    pub q: &'a [f64],
    pub v: &'a [f64],
    pub a: &'a [f64],
    pub load: &'a [f64],
    pub prev: &'a [SpringTrial],
    pub precision: Precision,
    // Empty when the correction and its low parts live on the device.
    pub tail: &'a [[f64; 2]],
    pub rtol: f64,
}

pub(super) struct Balance {
    pub rhs: Vec<f64>,
    pub internal: Vec<f64>,
    pub viscous: Vec<f64>,
    pub springs: Vec<SpringTrial>,
    pub worst: (f64, usize),
    pub residual_inf: f64,
}

struct Integrator<'a> {
    worker: Worker,
    #[cfg(feature = "cuda")]
    device_residual: bool,
    model: &'a Model,
    forces: std::sync::Arc<Forces>,
    elastic: Vec<f64>,
    gravity_q: Option<Vec<f64>>,
    gravity: Vec<f64>,
    gravity_reused: bool,
    gravity_wait_s: f64,
    gravity_plan_s: f64,
    influence: [Vec<f64>; 2],
    cache: Option<Factors>,
    linear_solver: LinearSolver,
    factorizations: usize,
    equilibrium_rtol: f64,
    newton: Newton,
    profile: Option<Profile>,
}

enum Numeric {
    Host(Box<Factor>),
    Condensed(Box<Condensed>),
    #[cfg(feature = "cuda")]
    Device,
}

struct Factors {
    h: f64,
    values: Vec<f64>,
    lu: Numeric,
    spring_tangents: Vec<f64>,
    initial_stress: bool,
}

#[derive(Default, Serialize, Deserialize)]
struct Step {
    time_s: f64,
    dt_s: f64,
    corrections: u32,
    residual_inf: f64,
}

impl<'a> Integrator<'a> {
    fn setup(model: &'a Model, input: &Input, worker: Worker) -> Result<Self> {
        // Reset per-record counters and factors exactly once. A rejected
        // factorization inside this record must not erase its accounting.
        #[cfg(feature = "cuda")]
        let worker = {
            let mut worker = worker;
            let condensed = matches!(input.linear_solver, Some(LinearSolver::CudaCondensed));
            let sparse = matches!(input.linear_solver, Some(LinearSolver::CudaSparse));
            if worker.gpu.as_mut().is_some_and(|lu| {
                !lu.restart(condensed || (sparse && model.effects.active()), sparse)
            }) {
                worker.gpu = None;
            }
            worker
        };
        let s = &model.system;
        let n = s.graph.ncols();
        let gravity = model.reduce(&model.load(&input.gravity)?);
        // Reduce physical inertia loads, preserving torques from eccentric masses.
        let influence = std::array::from_fn(|d| {
            let mut f = vec![0.; n];
            for (i, node) in model.nodes.iter().enumerate() {
                scatter(&model.map[i * 6 + d], node.mass[d], &mut f);
            }
            f
        });
        Ok(Self {
            worker,
            #[cfg(feature = "cuda")]
            device_residual: n > LARGE_FRAME
                && input.linear_solver == Some(LinearSolver::CudaSparse),
            model,
            forces: s.forces(input.rayleigh),
            elastic: Vec::new(),
            gravity_q: None,
            gravity,
            gravity_reused: false,
            gravity_wait_s: 0.,
            gravity_plan_s: 0.,
            influence,
            cache: None,
            linear_solver: input.linear_solver.unwrap_or_default(),
            factorizations: 0,
            equilibrium_rtol: input.equilibrium_rtol,
            newton: input.newton,
            profile: input.profile.then(Profile::default),
        })
    }

    fn linear_values(&self, h: f64, out: &mut Vec<f64>) {
        let s = &self.model.system;
        out.clone_from(&s.k);
        if h > 0. {
            for (i, v) in out.iter_mut().enumerate() {
                *v += 2. / h * self.forces.damping[i] + 4. / (h * h) * s.m[i];
            }
        }
    }

    fn set_elastic(&mut self, h: f64) {
        let mut values = std::mem::take(&mut self.elastic);
        self.linear_values(h, &mut values);
        if let Some(q) = &self.gravity_q {
            self.model.effects.initial_stress(q, &mut values);
        }
        self.elastic = values;
    }

    fn gravity_state(&mut self, input: &Input) -> Result<State> {
        // Gravity always uses full Newton, a fixed load ramp and a fixed
        // correction limit. The motion and its integration grid enter later.
        let eligible = matches!(
            self.linear_solver,
            LinearSolver::Condensed | LinearSolver::ElasticCondensed
        );
        #[cfg(feature = "cuda")]
        let eligible = eligible || self.linear_solver == LinearSolver::CudaSparse;
        let Some(cache) = self.model.gravity_cache.as_ref().filter(|_| eligible) else {
            return self.solve_gravity();
        };
        let mut slot = match cache.try_lock() {
            Ok(slot) => slot,
            Err(std::sync::TryLockError::Poisoned(_)) => anyhow::bail!("gravity cache poisoned"),
            Err(std::sync::TryLockError::WouldBlock) => {
                #[cfg(feature = "cuda")]
                // An initial-stress plan needs the converged gravity state.
                if self.linear_solver == LinearSolver::CudaSparse
                    && input.newton != Newton::InitialStress
                {
                    let s = &self.model.system;
                    if let Some(plans) = s.plans.get() {
                        let start = Instant::now();
                        plans.prepare(s, || {
                            self.set_elastic(input.dt_s / f64::from(input.subdivisions));
                            std::mem::take(&mut self.elastic)
                        });
                        self.gravity_plan_s = start.elapsed().as_secs_f64();
                    }
                }
                let start = Instant::now();
                let slot = cache
                    .lock()
                    .map_err(|_| anyhow::anyhow!("gravity cache poisoned"))?;
                self.gravity_wait_s = start.elapsed().as_secs_f64();
                slot
            }
        };
        if let Some(entry) = &*slot {
            if entry.solver == self.linear_solver
                && entry.rtol == self.equilibrium_rtol
                && entry.rayleigh == input.rayleigh
                && entry.load == self.gravity
            {
                self.gravity_reused = true;
                return Ok(entry.state.clone());
            }
            drop(slot);
            return self.solve_gravity();
        }
        let state = self.solve_gravity()?;
        // A full GPU retry changes the strategy for the rest of that record.
        // Each subsequent record must exercise that decision independently.
        #[cfg(feature = "cuda")]
        if self
            .worker
            .gpu
            .as_ref()
            .is_some_and(|lu| lu.stats().full_retry.is_some())
        {
            return Ok(state);
        }
        *slot = Some(Gravity {
            load: self.gravity.clone(),
            rayleigh: input.rayleigh,
            rtol: self.equilibrium_rtol,
            solver: self.linear_solver,
            state: state.clone(),
        });
        Ok(state)
    }

    fn solve_gravity(&mut self) -> Result<State> {
        let n = self.model.system.graph.ncols();
        let mut state = State {
            internal: vec![0.; n],
            q: vec![0.; n],
            v: vec![0.; n],
            a: vec![0.; n],
            load: vec![0.; n],
            viscous: vec![0.; n],
            springs: vec![SpringTrial::default(); self.model.effects.springs.len()],
        };
        let increments = if self.model.effects.active() { 10 } else { 1 };
        for j in 1..=increments {
            let p = self
                .gravity
                .iter()
                .map(|f| f * f64::from(j) / f64::from(increments))
                .collect();
            state = self.equilibrate(&state, p, 0., 30)?.0;
        }
        Ok(state)
    }

    fn new(model: &'a Model, input: &Input, worker: Worker) -> Result<(Self, State)> {
        let start = Instant::now();
        let mut solver = Self::setup(model, input, worker)?;
        solver.newton = Newton::Full;
        solver.profile = None;
        let state = solver.gravity_state(input)?;
        solver.factorizations = 0;
        // h changes from zero to the dynamic step. Keep the workspace,
        // invalidate the numeric factor through that change of h.
        solver.newton = input.newton;
        if solver.newton == Newton::InitialStress {
            solver.gravity_q = Some(state.q.clone());
        }
        if input.profile {
            solver.profile = Some(Profile {
                gravity_s: start.elapsed().as_secs_f64(),
                gravity_wait_s: solver.gravity_wait_s,
                gravity_plan_s: solver.gravity_plan_s,
                ..Default::default()
            });
        }
        Ok((solver, state))
    }

    fn correct(
        &mut self,
        q: &[f64],
        trials: &[SpringTrial],
        rhs: &[f64],
        h: f64,
        method: Newton,
        _device: bool,
    ) -> Result<Vec<f64>> {
        let s = &self.model.system;
        let effects = &self.model.effects;
        // In initial-stress mode the geometric forces still enter every residual.
        // The correction matrix is constant across steps only while h and all
        // spring tangents match. Never carry over a full-Newton rescue factor.
        let initial_stress = method == Newton::InitialStress;
        let new_step = self.cache.as_ref().is_none_or(|c| c.h != h);
        let refresh = self.cache.as_ref().is_none_or(|c| {
            c.h != h
                || (effects.active()
                    && (method == Newton::Full
                        || c.initial_stress != initial_stress
                        || c.spring_tangents
                            .iter()
                            .copied()
                            .ne(trials.iter().map(|trial| trial.tangent))))
        });
        #[cfg(feature = "cuda")]
        if !new_step
            && h > 0.
            && self.linear_solver == LinearSolver::CudaSparse
            && (refresh || _device)
        {
            let t = self.profile.as_ref().map(|_| Instant::now());
            let lu = self.worker.gpu.as_mut().unwrap();
            if _device {
                lu.start_resident(rhs)?;
            } else {
                lu.start_correction(rhs)?;
            }
            if let (Some(profile), Some(t)) = (&mut self.profile, t) {
                profile.early_launch_s += t.elapsed().as_secs_f64();
            }
        }
        if refresh {
            // Only the nonlinear terms change at fixed h. Rebuild the
            // elastic operator on first use, cutback, or return to a
            // longer step. Damping belongs to this record.
            let start = self.profile.as_ref().map(|_| Instant::now());
            if new_step {
                // Keep the cached step and its elastic operator consistent
                // even if the new factorization fails.
                self.cache = None;
                self.set_elastic(h);
            }
            // At fixed h only the nonlinear slots can differ from the
            // anchor. A failed refresh leaves no old factor.
            let (mut values, previous) = match self.cache.take() {
                Some(mut old) => {
                    if initial_stress && q.len() > LARGE_FRAME {
                        for &p in &effects.update_rows(s).positions {
                            old.values[p] = self.elastic[p];
                        }
                    } else {
                        old.values.copy_from_slice(&self.elastic);
                    }
                    (old.values, Some(old.lu))
                }
                None => (self.elastic.clone(), None),
            };
            if initial_stress {
                effects.material_tangent(trials, &mut values);
            } else {
                if self.gravity_q.is_some() {
                    // Replace the gravity stress term with the current
                    // geometric derivative. Do not count it twice.
                    self.linear_values(h, &mut values);
                }
                effects.tangent(q, trials, &mut values);
            }
            if let (Some(profile), Some(t)) = (&mut self.profile, start) {
                profile.assemble_s += t.elapsed().as_secs_f64();
            }
            let start = self.profile.as_ref().map(|_| Instant::now());
            // Only the elastic anchor plus a pure material correction
            // admits this decomposition. Gravity and full Newton use rows.
            let hinges = if initial_stress && q.len() > LARGE_FRAME {
                effects.hinge_changes(s, trials)
            } else {
                None
            };
            let lu = match self.linear_solver {
                LinearSolver::Condensed | LinearSolver::ElasticCondensed => {
                    let rows = effects.update_rows(s);
                    let elastic = self.linear_solver == LinearSolver::ElasticCondensed;
                    let mut lu = match previous {
                        Some(Numeric::Condensed(lu)) => lu,
                        _ if elastic => {
                            Box::new(Condensed::elastic_anchor(s, rows, &self.elastic)?)
                        }
                        _ => Box::new(Condensed::new(s, rows, &values)?),
                    };
                    if let Some(pairs) = hinges.as_deref().filter(|_| elastic) {
                        lu.update_hinges(s, rows, &values, pairs)?;
                    } else if elastic || !new_step {
                        lu.update(s, rows, &values)?;
                    }
                    Numeric::Condensed(lu)
                }
                LinearSolver::Dense => Numeric::Host(Box::new(s.dense_factor(&values)?)),
                LinearSolver::Sparse => Numeric::Host(Box::new(s.factor(&values)?)),
                #[cfg(feature = "cuda")]
                LinearSolver::CudaDense
                | LinearSolver::CudaCondensed
                | LinearSolver::CudaSparse => {
                    let sparse = matches!(self.linear_solver, LinearSolver::CudaSparse);
                    let condensed = matches!(self.linear_solver, LinearSolver::CudaCondensed)
                        || (sparse && effects.active());
                    let gpu = &mut self.worker.gpu;
                    if gpu.is_none() {
                        let rows = condensed.then(|| effects.update_rows(s));
                        *gpu = Some(Box::new(super::cuda::Lu::new(s, rows, sparse)?));
                    }
                    let elastic = (sparse && new_step).then_some(self.elastic.as_slice());
                    gpu.as_mut().unwrap().factor_update(
                        s,
                        &values,
                        h,
                        elastic,
                        hinges.as_deref().filter(|_| sparse),
                    )?;
                    Numeric::Device
                }
            };
            if let (Some(profile), Some(t)) = (&mut self.profile, start) {
                profile.factor_s += t.elapsed().as_secs_f64();
            }
            self.factorizations += 1;
            self.cache = Some(Factors {
                h,
                values,
                lu,
                initial_stress,
                spring_tangents: trials.iter().map(|trial| trial.tangent).collect(),
            });
        }
        let c = self.cache.as_mut().unwrap();
        let start = self.profile.as_ref().map(|_| Instant::now());
        let timer = self.profile.as_mut().map(|p| &mut p.linear_check_s);
        let result = match &mut c.lu {
            Numeric::Condensed(lu) => {
                s.check_solution(&c.values, rhs, lu.apply(effects.update_rows(s), rhs), timer)
            }
            Numeric::Host(lu) => s.check_solution(&c.values, rhs, lu.apply(rhs), timer),
            #[cfg(feature = "cuda")]
            Numeric::Device => self
                .worker
                .gpu
                .as_mut()
                .unwrap()
                .checked_solve(s, &c.values, rhs, timer),
        };
        if let (Some(profile), Some(t)) = (&mut self.profile, start) {
            profile.solve_check_s += t.elapsed().as_secs_f64();
        }
        result
    }

    fn balance(
        &mut self,
        x: &Iterate,
        _device: bool,
        _first: bool,
        start: Option<Instant>,
    ) -> Result<Balance> {
        // A first step without gravity can precede creation of a CUDA worker.
        // Gravity and small systems use the original host path.
        #[cfg(feature = "cuda")]
        if _device {
            let lu = self.worker.gpu.as_mut().unwrap();
            let result = lu.balance(self.model, &self.forces, x, _first)?;
            if let (Some(p), Some(t)) = (&mut self.profile, start) {
                let elapsed = t.elapsed().as_secs_f64();
                // Device time includes nonlinear trials, equilibrium and transfers.
                p.force_s += elapsed;
                if x.precision != Precision::Ordinary {
                    p.compensated_force_s += elapsed;
                }
            }
            return Ok(result);
        }
        let (mut internal, viscous) = match x.precision {
            Precision::Refined => self.forces.refined(x.q, x.v, x.tail),
            Precision::Compensated => self.forces.compensated(x.q, x.v),
            Precision::Ordinary => self.forces.apply(x.q, x.v),
        };
        let force_end = start.map(|_| Instant::now());
        let springs = self.model.effects.evaluate(x.q, x.prev, &mut internal)?;
        if let (Some(p), Some(t), Some(f)) = (&mut self.profile, start, force_end) {
            p.nonlinear_s += f.elapsed().as_secs_f64();
            let force_s = f.duration_since(t).as_secs_f64();
            p.force_s += force_s;
            if x.precision != Precision::Ordinary {
                p.compensated_force_s += force_s;
            }
        }
        let mut rhs = self.model.system.inertia(x.a);
        let mut residual_inf: f64 = 0.;
        let mut worst = (0., 0);
        for i in 0..x.q.len() {
            let r = x.load[i] - internal[i] - viscous[i] - rhs[i];
            let scale = x.load[i].abs() + internal[i].abs() + viscous[i].abs() + rhs[i].abs();
            ensure!(
                r.is_finite() && scale.is_finite() && x.a[i].is_finite(),
                "nonfinite residual at equation {i}"
            );
            let ratio = r.abs() / (1e-7 + x.rtol * scale);
            if ratio > worst.0 {
                worst = (ratio, i);
            }
            residual_inf = residual_inf.max(r.abs());
            rhs[i] = r;
        }
        Ok(Balance {
            rhs,
            internal,
            viscous,
            springs,
            worst,
            residual_inf,
        })
    }

    /// h = 0 denotes a static gravity increment. On a failed attempt all trial
    /// values are dropped. The caller alone can install a new committed state.
    fn equilibrate(
        &mut self,
        prev: &State,
        load: Vec<f64>,
        h: f64,
        limit: u32,
    ) -> Result<(State, Step)> {
        let n = prev.q.len();
        // A free predictor can cross both corners on reversal. For a
        // hinged frame start at committed deformation and use the Newmark
        // velocity and acceleration for zero displacement increment.
        let (mut q, mut v, mut a) = if h > 0. && !prev.springs.is_empty() {
            (
                prev.q.clone(),
                prev.v.iter().map(|x| -x).collect::<Vec<_>>(),
                (0..n)
                    .map(|i| -4. / h * prev.v[i] - prev.a[i])
                    .collect::<Vec<_>>(),
            )
        } else {
            (
                (0..n)
                    .map(|i| prev.q[i] + h * prev.v[i] + 0.25 * h * h * prev.a[i])
                    .collect(),
                (0..n).map(|i| prev.v[i] + 0.5 * h * prev.a[i]).collect(),
                vec![0.; n],
            )
        };
        // Choose one owner for the *entire* attempt. A worker created by
        // the first correction can take over at the next predictor.
        #[cfg(feature = "cuda")]
        let device = h > 0. && self.device_residual && self.worker.gpu.is_some();
        #[cfg(not(feature = "cuda"))]
        let device = false;
        let mut previous_residual = 0.;
        let mut method = self.newton;
        let mut compensate = false;
        // Small corrections can fall below one ulp of a floor displacement.
        // Retain the low part of a difficult iterate until this attempt ends.
        let mut low = Vec::new();
        let mut refined = false;
        for corrections in 0..=limit {
            let start = self.profile.as_ref().map(|_| Instant::now());
            let iterate = Iterate {
                q: &q,
                v: &v,
                a: &a,
                load: &load,
                prev: &prev.springs,
                tail: &low,
                precision: if refined {
                    Precision::Refined
                } else if compensate {
                    Precision::Compensated
                } else {
                    Precision::Ordinary
                },
                rtol: self.equilibrium_rtol,
            };
            let Balance {
                rhs,
                internal,
                viscous,
                springs,
                worst,
                residual_inf,
            } = self.balance(&iterate, device, corrections == 0, start)?;
            if let (Some(profile), Some(t)) = (&mut self.profile, start) {
                profile.residual_s += t.elapsed().as_secs_f64();
                profile.residual_evaluations += 1;
                if refined {
                    profile.refined_evaluations += 1;
                }
                if compensate || refined {
                    profile.compensated_evaluations += 1;
                }
            }
            if worst.0 <= 1. {
                #[cfg(feature = "cuda")]
                if device && corrections > 0 {
                    self.worker
                        .gpu
                        .as_mut()
                        .unwrap()
                        .read_iterate(&mut q, Some((&mut v, &mut a)))?;
                }
                let step = Step {
                    time_s: 0.,
                    dt_s: h,
                    corrections,
                    residual_inf,
                };
                return Ok((
                    State {
                        q,
                        v,
                        a,
                        load,
                        internal,
                        viscous,
                        springs,
                    },
                    step,
                ));
            }
            // Before abandoning the initial-stress tangent, distinguish
            // two near misses from a genuinely bad direction. For any
            // tangent, recover small increments on prolonged iterations.
            let refine = self.newton == Newton::InitialStress && compensate && worst.0 <= 32.;
            compensate = worst.0 <= 32.;
            ensure!(
                corrections < limit,
                "Newton limit {limit} reached at equation {}, residual {}",
                worst.1,
                rhs[worst.1]
            );
            let stalled = corrections > 0 && residual_inf >= 0.5 * previous_residual;
            // A poor direction should not consume the entire correction
            // budget. Once triggered, keep the complete tangent for the
            // rest of this attempt. A cutback starts a fresh attempt.
            if method == Newton::InitialStress && (stalled || corrections >= 5) {
                method = Newton::Full;
                if let Some(profile) = &mut self.profile {
                    profile.initial_stress_fallbacks += 1;
                }
            }
            let tangent = if method == Newton::Modified && (corrections == 0 || stalled) {
                Newton::Full
            } else {
                method
            };
            // A material-only refresh reads the new hinge branches but
            // needs no displacement. All other refreshes can assemble K(q).
            #[cfg(feature = "cuda")]
            if device && corrections > 0 && tangent != Newton::InitialStress {
                self.worker
                    .gpu
                    .as_mut()
                    .unwrap()
                    .read_iterate(&mut q, None)?;
            }
            let dq = self.correct(&q, &springs, &rhs, h, tangent, device)?;
            previous_residual = residual_inf;
            // On large initial-stress systems the second update can already
            // lose the increment needed to balance stiff, lightly loaded
            // rows. Retain it before classifying the direction as stalled.
            let early = h > 0.
                && self.newton == Newton::InitialStress
                && n > LARGE_FRAME
                && corrections >= 1;
            let was_refined = refined;
            refined |= refine || early || corrections >= 5;
            #[cfg(feature = "cuda")]
            if device {
                self.worker
                    .gpu
                    .as_mut()
                    .unwrap()
                    .increment(h, refined, was_refined)?;
                continue;
            }
            if refined && !was_refined {
                low.resize(n, [0.; 2]);
            }
            for i in 0..n {
                if refined {
                    add_correction(&mut q[i], &mut low[i][0], dq[i]);
                    if h > 0. {
                        add_correction(&mut v[i], &mut low[i][1], 2. / h * dq[i]);
                    }
                } else {
                    q[i] += dq[i];
                    if h > 0. {
                        v[i] += 2. / h * dq[i];
                    }
                }
                if h > 0. {
                    a[i] += 4. / (h * h) * dq[i];
                }
            }
        }
        unreachable!()
    }

    fn advance(
        &mut self,
        prev: &State,
        ground: [f64; 2],
        h: f64,
        limit: u32,
    ) -> Result<(State, Step)> {
        let load = (0..prev.q.len())
            .map(|i| {
                self.gravity[i]
                    - self.influence[0][i] * ground[0]
                    - self.influence[1][i] * ground[1]
            })
            .collect();
        self.equilibrate(prev, load, h, limit)
    }
}

#[derive(Default, Serialize, Deserialize, Clone)]
struct Energy {
    input_j: f64,
    damping_j: f64,
    kinetic_j: f64,
    internal_work_j: f64,
    balance_j: f64,
}

impl Energy {
    fn accept(&mut self, s: &System, prev: &State, next: &State) -> Result<()> {
        // On large frames millions of small work increments can disappear
        // against the accumulated earthquake energy. Sum each step locally
        // with compensation beyond the original 16K equation range.
        if next.q.len() > LARGE_FRAME {
            let mut input = Sum::default();
            let mut damping = Sum::default();
            let mut internal = Sum::default();
            for i in 0..next.q.len() {
                let du = (next.q[i] - prev.q[i]) * 0.5;
                input.add(du * (prev.load[i] + next.load[i]));
                damping.add(du * (prev.viscous[i] + next.viscous[i]));
                internal.add(du * (prev.internal[i] + next.internal[i]));
            }
            self.input_j += input.finish();
            self.damping_j += damping.finish();
            self.internal_work_j += internal.finish();
        } else {
            for i in 0..next.q.len() {
                let du = (next.q[i] - prev.q[i]) * 0.5;
                self.input_j += du * (prev.load[i] + next.load[i]);
                self.damping_j += du * (prev.viscous[i] + next.viscous[i]);
                self.internal_work_j += du * (prev.internal[i] + next.internal[i]);
            }
        }
        let mv = s.inertia(&next.v);
        self.kinetic_j = 0.5 * mv.iter().zip(&next.v).map(|(a, b)| a * b).sum::<f64>();
        self.balance_j = self.input_j - self.internal_work_j - self.damping_j - self.kinetic_j;
        ensure!(self.balance_j.is_finite(), "nonfinite energy");
        Ok(())
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Joint {
    #[serde(skip)]
    index: usize,
    u: Vec<Six>,
    absolute_xy_m_s2: Vec<[f64; 2]>,
}

#[derive(Default, Serialize, Deserialize)]
struct Peak {
    value: f64,
    time_s: f64,
}

#[derive(Serialize, Deserialize)]
struct Drift {
    nodes: [String; 2],
    #[serde(skip)]
    indices: [usize; 2],
    #[serde(skip)]
    height: f64,
    xy: Vec<[f64; 2]>,
    peak: [Peak; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    residual: Option<Residual>,
}

#[derive(Serialize, Deserialize)]
struct Residual {
    window_s: [f64; 2],
    mean_xy: [f64; 2],
    min_xy: [f64; 2],
    max_xy: [f64; 2],
}

impl Drift {
    fn summarize(&mut self, times: &[f64], [start, end]: [usize; 2]) {
        let samples = &self.xy[start..=end];
        // Integrate the same piecewise-linear reporting history for every
        // stepping strategy. Include the oscillation range in the window.
        let mean_xy = std::array::from_fn(|d| {
            samples
                .windows(2)
                .map(|a| 0.5 * a[0][d] + 0.5 * a[1][d])
                .sum::<f64>()
                / (end - start) as f64
        });
        let min_xy =
            std::array::from_fn(|d| samples.iter().map(|a| a[d]).fold(f64::INFINITY, f64::min));
        let max_xy = std::array::from_fn(|d| {
            samples
                .iter()
                .map(|a| a[d])
                .fold(f64::NEG_INFINITY, f64::max)
        });
        self.residual = Some(Residual {
            window_s: [times[start], times[end]],
            mean_xy,
            min_xy,
            max_xy,
        });
    }
}

#[derive(Default, Serialize, Deserialize)]
struct SpringHistory {
    rotation_rad: Vec<f64>,
    moment_nm: Vec<f64>,
    dissipated_j: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cumulative_plastic_rad: Option<Vec<f64>>,
    first_yield_s: Option<f64>,
}

#[derive(Default, Serialize, Deserialize)]
struct Shear {
    #[serde(skip)]
    members: Vec<ShearMember>,
    xy_n: Vec<[f64; 2]>,
}

#[derive(Default, Serialize, Deserialize)]
struct Report {
    story_shears: BTreeMap<String, Shear>,
    springs: BTreeMap<String, SpringHistory>,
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
                residual: None,
            });
        }
        let member_ids: BTreeMap<_, _> = model
            .members
            .iter()
            .enumerate()
            .map(|(i, m)| (m.id.as_str(), i))
            .collect();
        for (name, members) in &input.story_cuts {
            ensure!(
                !name.trim().is_empty() && !members.is_empty(),
                "empty story cut {name}"
            );
            let mut shear = Shear::default();
            let mut seen = std::collections::HashSet::new();
            let mut bounds = None;
            for id in members {
                let index = *member_ids
                    .get(id.as_str())
                    .with_context(|| format!("unknown story member {id}"))?;
                let z = model.members[index].nodes.map(|i| model.nodes[i].xyz[2]);
                ensure!(
                    z[1] > z[0] && z == *bounds.get_or_insert(z) && seen.insert(index),
                    "inconsistent or duplicate member {id} at story cut {name}"
                );
                shear
                    .members
                    .push(ShearMember::new(&model.members[index], index));
            }
            out.story_shears.insert(name.clone(), shear);
        }
        for spring in &model.effects.springs {
            out.springs.insert(
                spring.id.clone(),
                SpringHistory {
                    cumulative_plastic_rad: spring.deterioration.map(|_| Vec::new()),
                    ..Default::default()
                },
            );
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
        for (spring, trial) in model.effects.springs.iter().zip(&state.springs) {
            let record = self.springs.get_mut(&spring.id).unwrap();
            if trial.state.dissipated > 0. && record.first_yield_s.is_none() {
                record.first_yield_s = Some(t);
            }
            if emit {
                record.rotation_rad.push(trial.rotation);
                record.moment_nm.push(trial.moment);
                record.dissipated_j.push(trial.state.dissipated);
                if let Some(z) = &mut record.cumulative_plastic_rad {
                    z.push(trial.state.cumulative);
                }
            }
        }
        if emit {
            self.time_s.push(t);
            if !self.story_shears.is_empty() {
                let disp = model.expand(&state.q);
                for cut in self.story_shears.values_mut() {
                    let mut shear = [0.; 2];
                    for member in &cut.members {
                        let f = member.recover(&model.members, &disp);
                        shear[0] += f[0];
                        shear[1] += f[1];
                    }
                    ensure!(shear.iter().all(|x| x.is_finite()), "nonfinite story shear");
                    cut.xy_n.push(shear);
                }
            }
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
    #[cfg(feature = "cuda")]
    pub(super) fn same_fixed_operator(&self, other: &Self) -> bool {
        self.max_cutbacks == 0
            && other.max_cutbacks == 0
            && self.dt_s == other.dt_s
            && self.subdivisions == other.subdivisions
            && self.rayleigh == other.rayleigh
            && match (self.newton, other.newton) {
                (Newton::InitialStress, Newton::InitialStress) => self.same_gravity(other),
                (Newton::InitialStress, _) | (_, Newton::InitialStress) => false,
                _ => true,
            }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn same_gravity(&self, other: &Self) -> bool {
        self.linear_solver == other.linear_solver
            && self.equilibrium_rtol == other.equilibrium_rtol
            && self.rayleigh == other.rayleigh
            && self.gravity == other.gravity
    }

    pub(super) fn use_cuda(&mut self, _model: &Model) -> Result<()> {
        #[cfg(not(feature = "cuda"))]
        anyhow::bail!("structural CUDA requires a build with --features cuda");
        #[cfg(feature = "cuda")]
        {
            let eligible = || {
                _model
                    .effects
                    .update_rows(&_model.system)
                    .eligible(_model.system.graph.ncols())
            };
            self.linear_solver = Some(match self.linear_solver {
                Some(LinearSolver::ElasticCondensed) => {
                    anyhow::bail!("elastic_condensed is CPU only")
                }
                Some(LinearSolver::Sparse) => LinearSolver::CudaSparse,
                Some(LinearSolver::Condensed) => {
                    ensure!(
                        eligible(),
                        "condensation requires nonlinear terms in fewer than half the equations"
                    );
                    LinearSolver::CudaCondensed
                }
                None if eligible() => LinearSolver::CudaCondensed,
                _ => LinearSolver::CudaDense,
            });
            Ok(())
        }
    }

    fn residual_window(&self) -> Result<Option<[usize; 2]>> {
        let Some(times) = self.residual_window_s else {
            return Ok(None);
        };
        let samples = times.map(|t| t / self.dt_s);
        ensure!(
            !self.drifts.is_empty()
                && samples.iter().all(|&x| x >= 0.
                    && x.round() < self.ground_xy_m_s2.len() as f64
                    && (x - x.round()).abs() < 1e-8),
            "residual_window_s requires drift channels and times on the reporting grid"
        );
        let [start, end] = samples.map(|x| x.round() as usize);
        ensure!(start < end, "residual window must have positive duration");
        ensure!(
            self.ground_xy_m_s2[start..]
                .iter()
                .all(|pair| (0..2).all(|d| pair[d] == 0. || self.scale_xy[d] == 0.)),
            "residual window must follow the final nonzero ground acceleration"
        );
        Ok(Some([start, end]))
    }

    pub fn run(
        &self,
        model: &Model,
        checkpoint: Option<&Checkpoint>,
        worker: &mut Worker,
    ) -> Result<Value> {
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
        ensure!(
            (1..=100).contains(&self.max_iterations) && self.max_cutbacks <= 12,
            "invalid Newton or cutback limits"
        );
        ensure!(
            self.equilibrium_rtol > 0. && self.equilibrium_rtol <= default_rtol(),
            "equilibrium_rtol must be positive and at most 1e-10"
        );
        if matches!(self.linear_solver, Some(LinearSolver::Dense)) {
            ensure!(
                model.system.graph.ncols() <= 512,
                "dense history solver limited to 512 equations"
            );
        }
        #[cfg(feature = "cuda")]
        if matches!(
            self.linear_solver,
            Some(LinearSolver::CudaDense | LinearSolver::CudaCondensed)
        ) {
            super::cuda::validate_size(model.system.graph.ncols())?;
        }
        #[cfg(feature = "cuda")]
        if matches!(self.linear_solver, Some(LinearSolver::CudaSparse)) {
            ensure!(
                model.system.graph.ncols() <= super::condensed::MAX_SPARSE_EQUATIONS,
                "sparse CUDA solver limited to {} equations",
                super::condensed::MAX_SPARSE_EQUATIONS
            );
        }
        if matches!(
            self.linear_solver,
            Some(LinearSolver::Condensed | LinearSolver::ElasticCondensed)
        ) {
            let n = model.system.graph.ncols();
            let rows = model.effects.update_rows(&model.system);
            ensure!(
                rows.eligible(n),
                "condensation requires nonlinear terms in fewer than half the equations"
            );
            rows.check_storage(n)?;
        }
        let window = self.residual_window()?;
        let layout = Report::new(model, self)?;
        let saved = checkpoint
            .map(Checkpoint::load::<Progress>)
            .transpose()?
            .flatten();
        let (mut solver, mut progress, restored_steps) = if let Some(mut saved) = saved {
            saved.bind(model, self, layout)?;
            // Reconstruct the same fixed operator as an uninterrupted
            // analysis. The saved dynamic state remains authoritative.
            let mut solver = if self.newton == Newton::InitialStress {
                Integrator::new(model, self, std::mem::take(worker))?.0
            } else {
                Integrator::setup(model, self, std::mem::take(worker))?
            };
            solver.factorizations = saved.factorizations;
            let count = saved.accepted.len();
            (solver, saved, Some(count))
        } else {
            let (solver, state) = Integrator::new(model, self, std::mem::take(worker))
                .context("gravity equilibrium")?;
            (solver, Progress::new(state, layout, model)?, None)
        };
        let divisions = f64::from(self.subdivisions);
        let h = self.dt_s / divisions;
        ensure!(
            (4. / (h * h)).is_finite() && h * h > 0. && (h * h).is_finite(),
            "invalid time increment"
        );
        let last = self.ground_xy_m_s2.len() - 1;
        while progress.report.time_s.len() <= last {
            let i = progress.report.time_s.len() - 1;
            let j = progress.subdivision;
            if progress.pending.is_empty() {
                progress.pending.push(Span::default());
            }
            let span = *progress.pending.last().unwrap();
            let (lo, hi) = span.bounds();
            let fraction = (f64::from(j) + hi) / divisions;
            let t = (i as f64 + fraction) * self.dt_s;
            let dt = h * (hi - lo);
            let ground = std::array::from_fn(|d| {
                ((1. - fraction) * self.ground_xy_m_s2[i][d]
                    + fraction * self.ground_xy_m_s2[i + 1][d])
                    * self.scale_xy[d]
            });
            ensure!(
                ground.iter().all(|a| a.is_finite()),
                "nonfinite scaled acceleration"
            );
            let result = solver.advance(&progress.state, ground, dt, self.max_iterations);
            progress.factorizations = solver.factorizations;
            match result {
                Ok((next, mut step)) => {
                    let start = solver.profile.as_ref().map(|_| Instant::now());
                    let emit = hi == 1. && j + 1 == self.subdivisions;
                    progress
                        .energy
                        .accept(&model.system, &progress.state, &next)?;
                    progress.report.sample(model, &next, t, ground, emit)?;
                    if let (Some(profile), Some(t)) = (&mut solver.profile, start) {
                        profile.recover_s += t.elapsed().as_secs_f64();
                    }
                    progress.state = next;
                    step.time_s = t;
                    progress.accepted.push(step);
                    progress.pending.pop();
                    if progress.pending.is_empty() {
                        progress.subdivision = (j + 1) % self.subdivisions;
                    }
                    if emit {
                        progress.report.energy.push(progress.energy.clone());
                        if let Some(file) = checkpoint {
                            if i + 1 < last && (i + 1) % file.every == 0 {
                                file.save(&progress)?;
                            }
                        }
                    }
                }
                Err(err) => {
                    let start = (i as f64 + (f64::from(j) + lo) / divisions) * self.dt_s;
                    if span.depth == self.max_cutbacks {
                        // Keep the failed interval on the stack. A restart retries
                        // it from the last committed (possibly off-grid) state.
                        if let Some(file) = checkpoint {
                            file.save(&progress)?;
                        }
                        return Err(err).with_context(|| {
                            format!(
                                "last accepted time {start} s, failed dt {dt} s at depth {}",
                                span.depth
                            )
                        });
                    }
                    progress
                        .rejected
                        .push(json!({"start_s":start,"dt_s":dt,"error":format!("{err:#}")}));
                    progress.pending.pop();
                    // Visit the left child first, retaining its right sibling.
                    for offset in [1, 0] {
                        progress.pending.push(Span {
                            part: 2 * span.part + offset,
                            depth: span.depth + 1,
                        });
                    }
                }
            }
        }
        if let Some(file) = checkpoint {
            file.save(&progress)?;
        }
        if let Some(window) = window {
            for drift in &mut progress.report.drifts {
                drift.summarize(&progress.report.time_s, window);
            }
        }
        #[cfg(feature = "cuda")]
        let gpu = match solver.cache.as_ref().map(|c| &c.lu) {
            Some(Numeric::Device) => {
                let stats = solver.worker.gpu.as_ref().unwrap().stats();
                if let Some(profile) = &mut solver.profile {
                    profile.cuda_setup = Some(stats.setup);
                }
                serde_json::to_value(stats)?
            }
            _ => Value::Null,
        };
        #[cfg(not(feature = "cuda"))]
        let gpu = Value::Null;
        *worker = solver.worker;
        Ok(
            json!({"gpu":gpu,"gravity_reused":solver.gravity_reused,"history":progress.report,"steps":progress.accepted.len(),"accepted":progress.accepted,
            "cutbacks":progress.rejected,"restored_steps":restored_steps,
            "dynamic_factorizations":solver.factorizations,"newton":self.newton,"linear_solver":solver.linear_solver,"profile":solver.profile}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::{model, Case, Suite};

    #[cfg(feature = "cuda")]
    #[test]
    fn resident_equilibrium_matches_checked_host_trials_and_rolls_back() {
        for cyclic in [false, true] {
            compare_residuals(cyclic);
        }
    }

    #[cfg(feature = "cuda")]
    fn compare_residuals(cyclic: bool) {
        let mut raw: Value =
            serde_json::from_str(include_str!("../../benchmarks/seismic/s1-nonlinear.json"))
                .unwrap();
        if cyclic {
            for spring in raw["springs"].as_array_mut().unwrap().iter_mut().step_by(2) {
                spring["deterioration"] = json!({"capacity_rad":0.27,"residual_fraction":0.28});
            }
        }
        let model = serde_json::from_value::<model::Input>(raw)
            .unwrap()
            .compile()
            .unwrap();
        let mut suite: Suite = serde_json::from_str(include_str!(
            "../../benchmarks/seismic/s1-nonlinear-suite.json"
        ))
        .unwrap();
        let Case::History { mut input, .. } = suite.cases.pop().unwrap() else {
            panic!()
        };
        input.linear_solver = Some(LinearSolver::CudaSparse);
        input.equilibrium_rtol = 1e-12;
        input.profile = true;
        let mut worker = Worker::default();
        for (method, damping) in [
            (Newton::InitialStress, input.rayleigh),
            (Newton::Full, [0., 0.]),
            (Newton::Modified, [0.18, 0.001]),
        ] {
            input.newton = method;
            input.rayleigh = damping;
            // Keep the CUDA factorization identical. Only the owner of the
            // dynamic state, force products and equilibrium check differs.
            let (mut host, mut committed) =
                Integrator::new(&model, &input, Worker::default()).unwrap();
            let (mut gpu, _) = Integrator::new(&model, &input, worker).unwrap();
            gpu.device_residual = true;
            let h = input.dt_s;
            let mut yielded = false;
            for (i, &ground) in input.ground_xy_m_s2.iter().enumerate().skip(1) {
                if i == 15 {
                    // Reject after changing the trial state, then restart
                    // from the identical committed state on a different grid.
                    assert!(gpu.advance(&committed, [60., -50.], h * 0.5, 1).is_err());
                }
                let (expected, s) = host.advance(&committed, ground, h, 30).unwrap();
                let (actual, t) = gpu.advance(&committed, ground, h, 30).unwrap();
                assert_eq!(s.corrections, t.corrections);
                assert_eq!(s.residual_inf, t.residual_inf);
                assert_eq!(expected.q, actual.q);
                assert_eq!(expected.v, actual.v);
                assert_eq!(expected.a, actual.a);
                assert_eq!(expected.internal, actual.internal);
                assert_eq!(expected.viscous, actual.viscous);
                assert_eq!(expected.springs, actual.springs);
                yielded |= actual.springs.iter().any(|s| s.state.dissipated > 0.);
                committed = actual;
            }
            assert!(yielded);
            assert_eq!(
                committed.springs.iter().any(|s| s.state.cumulative > 0.),
                cyclic
            );
            let profile = gpu.profile.as_ref().unwrap();
            assert_eq!(
                gpu.worker
                    .gpu
                    .as_ref()
                    .unwrap()
                    .stats()
                    .equilibrium_evaluations,
                profile.residual_evaluations as u64
            );
            worker = gpu.worker;
        }
    }

    #[test]
    fn tiny_newmark_corrections_survive_balanced_stiffness_and_damping() {
        use crate::structure::linear::Assembly;
        let mut a = Assembly::default();
        let relative = vec![(0, 1.), (1, -1.)];
        let k = 2_f64.powi(45);
        a.add(&relative, &relative, k, 0.);
        let support = vec![(1, 1.)];
        a.add(&support, &support, k, 0.);
        let s = a.finish(&["a".into(), "b".into()]).unwrap();
        let forces = s.forces([0., 0.125]);
        let mut q = [1., 1.];
        let mut v = [-64., -64.];
        let mut tail = [[0.; 2]; 2];
        let step = 2_f64.powi(-55);
        add_correction(&mut q[0], &mut tail[0][0], step);
        add_correction(&mut v[0], &mut tail[0][1], 64. * step);
        let (elastic, viscous) = forces.compensated(&q, &v);
        assert_eq!((elastic[0], viscous[0]), (0., 0.));
        let f = step * k;
        let (elastic, viscous) = forces.refined(&q, &v, &tail);
        assert_eq!((elastic[0], viscous[0]), (f, 8. * f));
        add_correction(&mut q[0], &mut tail[0][0], -step);
        add_correction(&mut v[0], &mut tail[0][1], -64. * step);
        assert_eq!(tail, [[0.; 2]; 2]);
    }

    #[test]
    fn rejected_yield_trials_match_prescribed_substeps() {
        let model: model::Input =
            serde_json::from_str(include_str!("../../benchmarks/seismic/s1-nonlinear.json"))
                .unwrap();
        let model = model.compile().unwrap();
        let mut suite: Suite = serde_json::from_str(include_str!(
            "../../benchmarks/seismic/s1-nonlinear-suite.json"
        ))
        .unwrap();
        let Case::History { mut input, .. } = suite.cases.pop().unwrap() else {
            panic!()
        };
        input.ground_xy_m_s2.truncate(25);
        input.max_iterations = 2;
        input.max_cutbacks = 3;
        let adaptive = input.run(&model, None, &mut Worker::default()).unwrap();
        assert_eq!(adaptive["cutbacks"].as_array().unwrap().len(), 3);
        assert_eq!(adaptive["steps"], 27);
        let result = &adaptive["history"];
        assert_eq!(result["time_s"].as_array().unwrap().len(), 25);

        // Independently prescribe the same accepted grid with a full iteration
        // budget and no rejected trials or retry logic.
        let (mut solver, mut state) = Integrator::new(&model, &input, Worker::default()).unwrap();
        let mut work = Energy::default();
        for (i, pair) in input.ground_xy_m_s2.windows(2).enumerate() {
            let n = if i == 23 { 4 } else { 1 };
            for j in 1..=n {
                let f = f64::from(j) / f64::from(n);
                let ground = std::array::from_fn(|d| {
                    ((1. - f) * pair[0][d] + f * pair[1][d]) * input.scale_xy[d]
                });
                let (next, _) = solver
                    .advance(&state, ground, input.dt_s / f64::from(n), 20)
                    .unwrap();
                work.accept(&model.system, &state, &next).unwrap();
                state = next;
            }
        }
        assert_eq!(json!(work), result["energy"][24]);
        for (spring, trial) in model.effects.springs.iter().zip(&state.springs) {
            let record = &result["springs"][&spring.id];
            assert_eq!(record["rotation_rad"][24], trial.rotation);
            assert_eq!(record["moment_nm"][24], trial.moment);
            assert_eq!(record["dissipated_j"][24], trial.state.dissipated);
        }
        assert!(state.springs.iter().any(|x| x.state.dissipated > 0.));
    }
}
