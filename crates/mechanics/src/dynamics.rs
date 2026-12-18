//! Lumped-mass central differences shared by the Rayon and PTX backends.
use crate::{mtv, Block, Case, Grid, V, ZERO};

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Element {
    piola: Block,
    energy: f64,
    min_j: f64,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Node {
    pub velocity: V,
    pub mass: f64,
    work: f64,
}

/// Values of the scalar drive multiplying the prescribed displacement field.
/// The host evaluates the load curve once per step for both backends.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Step {
    pub dt: f64,
    pub next: f64,
    pub increment_in: f64,
    pub increment_out: f64,
    pub rate: f64,
    pub acceleration: f64,
    pub initial_rate: f64,
    pub first: u32,
    pub last: u32,
    pub sample: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Totals {
    pub strain: f64,
    pub kinetic: f64,
    pub work: f64,
    pub min_j: f64,
    pub reaction: V,
    pub torque_x: f64,
    pub probe_u: V,
    pub probe_v: V,
}

impl Totals {
    pub const EMPTY: Self = Self {
        strain: 0.,
        kinetic: 0.,
        work: 0.,
        min_j: f64::INFINITY,
        reaction: ZERO,
        torque_x: 0.,
        probe_u: ZERO,
        probe_v: ZERO,
    };

    pub fn combine(self, b: Self) -> Self {
        Self {
            strain: self.strain + b.strain,
            kinetic: self.kinetic + b.kinetic,
            work: self.work + b.work,
            min_j: self.min_j.min(b.min_j),
            reaction: self.reaction + b.reaction,
            torque_x: self.torque_x + b.torque_x,
            probe_u: self.probe_u + b.probe_u,
            probe_v: self.probe_v + b.probe_v,
        }
    }
}

impl Grid {
    pub fn probe(self) -> usize {
        self.offset(7) * (self.n as usize / 2)
    }

    pub fn initial(self, i: usize, density: f64, rate: f64) -> (V, Node) {
        // Each P1 tetra contributes a quarter of its reference mass to each node.
        let mut count = 0;
        self.incident(i, |_, _, _, _, _| count += 1);
        let mut node = Node {
            mass: density * count as f64 / (4. * self.elements() as f64),
            ..Node::default()
        };
        let x = self.coord(i)[0] as f64 / self.n as f64;
        let mut u = ZERO;
        if matches!(self.case, Case::Vibration) && !self.fixed(i) {
            u.0[0] = self.load * libm::sin(core::f64::consts::PI * x);
        } else if matches!(self.case, Case::Patch) {
            // A linear-in-time affine shear has a uniform velocity gradient.
            node.velocity.0[1] = self.load * x * rate;
        } else if self.fixed(i) {
            node.velocity = self.lift(i) * rate;
        }
        (u, node)
    }

    #[inline(always)]
    pub fn update_element(self, e: usize, u: &[V], element: &mut Element, first: bool) {
        let m = self.state(e, u);
        element.piola = core::array::from_fn(|k| m.f[k] * m.s + m.h[k] * m.q);
        element.energy = m.energy;
        // Keep a failed intermediate step visible even with sparse history output.
        let j = if m.energy.is_finite() {
            m.j
        } else {
            f64::NEG_INFINITY
        };
        element.min_j = if first { j } else { j.min(element.min_j) };
    }

    #[inline(always)]
    pub fn advance_node(
        self,
        i: usize,
        u: &mut V,
        node: &mut Node,
        elements: &[Element],
        step: Step,
    ) -> Totals {
        let mut force = ZERO;
        self.incident(i, |e, local, _, gradients, _| {
            force = force + mtv(elements[e].piola, gradients[local]);
        });
        let n = self.n as usize;
        force = force * (1. / (6 * n * n) as f64);

        let mut sample = Totals::EMPTY;
        let old_u = *u;
        let velocity;
        if self.fixed(i) {
            let direction = self.lift(i);
            velocity = direction * step.rate;
            let generalized_force = force.dot(direction);
            node.work += 0.5 * step.increment_in * generalized_force;
            if step.sample != 0 {
                // Boundary inertia contributes the exact change of prescribed kinetic energy.
                sample.work = node.work
                    + 0.5
                        * node.mass
                        * direction.dot(direction)
                        * (step.rate * step.rate - step.initial_rate * step.initial_rate);
                if self.coord(i)[0] == n {
                    sample.reaction = force + direction * (node.mass * step.acceleration);
                    sample.torque_x = self.torque_x(i, old_u, sample.reaction);
                }
            }
            node.work += 0.5 * step.increment_out * generalized_force;
            if step.last == 0 {
                *u = direction * step.next;
            }
            node.velocity = velocity;
        } else {
            if matches!(self.case, Case::Vibration) {
                // Rollers on lateral faces prevent normal motion, allowing axial waves.
                let [_, y, z] = self.coord(i);
                if y == 0 || y == n {
                    force.0[1] = 0.;
                }
                if z == 0 || z == n {
                    force.0[2] = 0.;
                }
            }
            let half_kick = force * (-0.5 * step.dt / node.mass);
            // The input velocity is at t - dt/2 except for the initial condition.
            velocity = if step.first != 0 {
                node.velocity
            } else {
                node.velocity + half_kick
            };
            if step.last != 0 {
                node.velocity = velocity;
            } else {
                node.velocity = velocity + half_kick;
                *u = *u + node.velocity * step.dt;
            }
        }
        if step.sample != 0 {
            sample.kinetic = 0.5 * node.mass * velocity.dot(velocity);
            if i == self.probe() {
                sample.probe_u = old_u;
                sample.probe_v = velocity;
            }
            // Assign the six elements of each cell to one diagnostic worker.
            if i < n * n * n {
                for m in &elements[6 * i..6 * i + 6] {
                    sample.strain += m.energy;
                    sample.min_j = sample.min_j.min(m.min_j);
                }
                sample.strain /= self.elements() as f64;
            }
        }
        sample
    }
}
