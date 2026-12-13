use anyhow::{bail, ensure, Result};
use mechanics::{Grid, V};
use serde::Serialize;
use std::time::Instant;

pub trait Backend {
    fn lift(&mut self, fraction: f64) -> Result<()>;
    fn evaluate(&mut self, fraction: f64) -> Result<(f64, f64)>; // residual norm, min J
    fn linearize(&mut self) -> Result<()>;
    fn cg_start(&mut self) -> Result<f64>;
    fn cg_apply(&mut self) -> Result<f64>;
    fn cg_update(&mut self, alpha: f64) -> Result<f64>;
    fn cg_direction(&mut self, beta: f64) -> Result<()>;
    fn save_base(&mut self) -> Result<()>;
    fn trial(&mut self, alpha: f64) -> Result<()>;
    fn finish(&mut self) -> Result<(Vec<V>, Vec<V>, f64)>;
}
pub struct Controls {
    pub steps: usize,
    pub tol: f64,
    pub cg_tol: f64,
    pub max_cg: usize,
    pub max_newton: usize,
}
#[derive(Serialize)]
pub struct Step {
    pub newton: usize,
    pub cg: usize,
    pub backtracks: usize,
    pub residual: f64,
    pub min_j: f64,
}
#[derive(Serialize)]
pub struct Report {
    pub case: String,
    pub backend: String,
    pub threads: usize,
    pub n: u32,
    pub elements: usize,
    pub dofs: usize,
    pub load: f64,
    pub mu: f64,
    pub bulk: f64,
    pub tol: f64,
    pub cg_tol: f64,
    pub energy: f64,
    pub reaction: [f64; 3],
    pub left_reaction: [f64; 3],
    pub torque_x: f64,
    pub steps: Vec<Step>,
    pub solve_s: f64,
    pub setup_s: f64,
}
pub fn solve<B: Backend>(
    b: &mut B,
    g: Grid,
    controls: &Controls,
    name: &str,
    threads: usize,
    setup_s: f64,
) -> Result<(Report, Vec<V>)> {
    let start = Instant::now();
    let mut steps = vec![];
    for step in 1..=controls.steps {
        let fraction = step as f64 / controls.steps as f64;
        b.lift(1. / controls.steps as f64)?;
        let (mut residual, mut min_j) = b.evaluate(fraction)?;
        ensure!(
            min_j > 0. && residual.is_finite(),
            "invalid load predictor at increment {step}; reduce the load increment"
        );
        let mut s = Step {
            newton: 0,
            cg: 0,
            backtracks: 0,
            residual,
            min_j,
        };
        while residual > controls.tol * g.mu / g.n as f64 {
            ensure!(
                s.newton < controls.max_newton,
                "Newton limit at increment {step}, residual {residual:e}"
            );
            b.linearize()?;
            let mut rz = b.cg_start()?;
            ensure!(
                rz.is_finite() && rz > 0.,
                "nonpositive preconditioned residual"
            );
            let target = rz * controls.cg_tol.powi(2);
            let mut it = 0;
            while rz > target {
                ensure!(
                    it < controls.max_cg,
                    "PCG iteration limit at increment {step}"
                );
                let pap = b.cg_apply()?;
                ensure!(
                    pap > 0. && pap.is_finite(),
                    "tangent is not positive definite at increment {step}"
                );
                let next = b.cg_update(rz / pap)?;
                ensure!(next >= 0. && next.is_finite(), "invalid PCG residual");
                if next > target {
                    b.cg_direction(next / rz)?;
                }
                rz = next;
                it += 1;
            }
            s.cg += it;
            b.save_base()?;
            let mut alpha = 1.;
            loop {
                b.trial(alpha)?;
                let (r, j) = b.evaluate(fraction)?;
                if j > 0. && r.is_finite() && r <= (1. - 0.0001 * alpha) * residual {
                    (residual, min_j) = (r, j);
                    break;
                }
                alpha *= 0.5;
                s.backtracks += 1;
                if alpha < 1. / 4096. {
                    bail!("Newton line search failed at increment {step}");
                }
            }
            s.newton += 1;
        }
        (s.residual, s.min_j) = (residual, min_j);
        steps.push(s);
    }
    let (u, forces, energy) = b.finish()?;
    let mut reaction = V::default();
    let mut left = V::default();
    let mut torque = 0.;
    for (i, &force) in forces.iter().enumerate() {
        let [x, y, z] = g.coord(i);
        if x == g.n as usize {
            reaction = reaction + force;
            let ry = y as f64 / g.n as f64 - 0.5 + u[i].0[1];
            let rz = z as f64 / g.n as f64 - 0.5 + u[i].0[2];
            torque += ry * force.0[2] - rz * force.0[1];
        } else if x == 0 {
            left = left + force;
        }
    }
    ensure!(energy.is_finite(), "nonfinite strain energy");
    Ok((
        Report {
            case: format!("{:?}", g.case).to_lowercase(),
            backend: name.into(),
            threads,
            n: g.n,
            elements: g.elements(),
            dofs: g.nodes() * 3,
            load: g.load,
            mu: g.mu,
            bulk: g.bulk,
            tol: controls.tol,
            cg_tol: controls.cg_tol,
            energy,
            reaction: reaction.0,
            left_reaction: left.0,
            torque_x: torque,
            steps,
            solve_s: start.elapsed().as_secs_f64(),
            setup_s,
        },
        u,
    ))
}
