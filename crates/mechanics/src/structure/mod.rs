//! Allocation-free frame mechanics. Joint order is x, y, z, rx, ry, rz.
//! Forces are the nodal actions required to maintain the supplied displacement.
use crate::{mtv, mv, Block, V};

pub type Ends = [f64; 12];
pub type Stiffness = [Ends; 12];

/// Right-handed local axes, stored as rows in global coordinates.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Basis {
    pub axes: Block,
    pub length: f64,
}

fn unit(v: V) -> Result<(V, f64), &'static str> {
    let length = libm::sqrt(v.dot(v));
    if !length.is_normal() {
        return Err("zero or nonfinite direction");
    }
    Ok((v * (1. / length), length))
}

impl Basis {
    /// Project the supplied y direction into the plane normal to i -> j.
    pub fn new(i: V, j: V, y: V) -> Result<Self, &'static str> {
        let (x, length) = unit(j - i).map_err(|_| "invalid member length")?;
        let cross = x.cross(unit(y)?.0);
        if cross.dot(cross) < 1e-20 {
            return Err("local y reference parallel to member");
        }
        let z = unit(cross)?.0;
        Ok(Self {
            axes: [x, z.cross(x), z],
            length,
        })
    }

    pub fn to_local(self, values: Ends) -> Ends {
        self.transform(values, mv)
    }

    pub fn to_global(self, values: Ends) -> Ends {
        self.transform(values, mtv)
    }

    fn transform(self, mut values: Ends, apply: impl Fn(Block, V) -> V) -> Ends {
        for v in values.as_chunks_mut::<3>().0 {
            let r = apply(self.axes, V([v[0], v[1], v[2]]));
            v.copy_from_slice(&r.0);
        }
        values
    }

    /// Rotate both indices of the local tangent. No explicit 12x12 rotation.
    pub fn stiffness(self, local: &Stiffness) -> Stiffness {
        let mut k = local.map(|row| self.to_global(row));
        for j in 0..12 {
            let col = self.to_global(core::array::from_fn(|i| k[i][j]));
            for i in 0..12 {
                k[i][j] = col[i];
            }
        }
        k
    }
}

/// Section rigidities. Bending about local y uses E*Iy, and likewise for z.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Section {
    pub ea: f64,
    pub gj: f64,
    pub eiy: f64,
    pub eiz: f64,
}

fn positive(x: f64) -> bool {
    x > 0. && x.is_finite()
}

fn add_mode<const N: usize>(k: &mut Stiffness, scale: f64, terms: [(usize, f64); N]) {
    for (i, a) in terms {
        for (j, b) in terms {
            k[i][j] += scale * a * b;
        }
    }
}

pub fn axial(length: f64, ea: f64) -> Result<Stiffness, &'static str> {
    if !positive(length) || !positive(ea) || !positive(ea / length) {
        return Err("invalid axial rigidity or length");
    }
    let mut k = [[0.; 12]; 12];
    add_mode(&mut k, ea / length, [(0, -1.), (6, 1.)]);
    Ok(k)
}

impl Section {
    /// Euler–Bernoulli tangent for a prismatic beam without end releases.
    pub fn elastic(self, length: f64) -> Result<Stiffness, &'static str> {
        let mut k = axial(length, self.ea)?;
        if ![self.gj, self.eiy, self.eiz].into_iter().all(positive) {
            return Err("expected positive finite torsion and bending rigidities");
        }
        add_mode(&mut k, self.gj / length, [(3, -1.), (9, 1.)]);
        // Each bending plane has two deformation modes: rotation relative
        // to the chord, and end-rotation difference. +Ry bends toward -z.
        for (u, r, sign, ei) in [(1, 5, 1., self.eiz), (2, 4, -1., self.eiy)] {
            let half = sign * length * 0.5;
            add_mode(
                &mut k,
                12. * ei / length / length / length,
                [(u, 1.), (u + 6, -1.), (r, half), (r + 6, half)],
            );
            add_mode(&mut k, ei / length, [(r, -1.), (r + 6, 1.)]);
        }
        if !k.iter().flatten().all(|x| x.is_finite()) || !(0..12).all(|i| positive(k[i][i])) {
            return Err("beam stiffness outside numerical range");
        }
        Ok(k)
    }
}

pub fn action(k: &Stiffness, u: &Ends) -> Ends {
    core::array::from_fn(|i| k[i].iter().zip(u).map(|(a, b)| a * b).sum())
}

/// Symmetric I-section with rectangular flanges and web, in SI units.
/// Compression is prescribed and constant, independent of frame motion.
#[derive(Clone, Copy, Debug)]
pub struct WideFlange {
    pub depth_m: f64,
    pub flange_width_m: f64,
    pub flange_thickness_m: f64,
    pub web_thickness_m: f64,
    pub flange_yield_pa: f64,
    pub web_yield_pa: f64,
}

impl WideFlange {
    /// Strong-axis fully plastic moment in N m. Locate the plastic neutral
    /// axis from force equilibrium at the specified compressive load. Reject
    /// a vanishing or negative reserve rather than clipping it to a spring.
    pub fn plastic_moment(self, compression_n: f64) -> Option<f64> {
        let Self {
            depth_m: d,
            flange_width_m: b,
            flange_thickness_m: t,
            web_thickness_m: w,
            flange_yield_pa: fy,
            web_yield_pa: wy,
        } = self;
        if ![d, b, t, w, fy, wy]
            .into_iter()
            .all(|x| x.is_finite() && x > 0.)
            || w > b
            || 2. * t >= d
            || compression_n < 0.
            || !compression_n.is_finite()
        {
            return None;
        }
        let h = d * 0.5 - t;
        let flange = b * fy;
        let web = w * wy;
        let web_capacity = 2. * web * h;
        let squash = web_capacity + 2. * flange * t;
        if !squash.is_finite() || compression_n >= squash {
            return None;
        }
        let moment = if compression_n <= web_capacity {
            let offset = 0.5 * compression_n / web;
            flange * t * (d - t) + web * (h - offset) * (h + offset)
        } else {
            // In the flange, only the tensile strip differs from a
            // uniform compressive stress block whose first moment is zero.
            let strip = 0.5 * (squash - compression_n) / flange;
            flange * strip * (d - strip)
        };
        (moment > 0. && moment.is_finite()).then_some(moment)
    }
}

/// Bilinear rotational spring with kinematic hardening. A linear spring of
/// stiffness b*K acts in parallel with an elastic-perfectly plastic slider.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Bilinear {
    pub k: f64,
    pub yield_moment: f64,
    pub b: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct SpringState {
    pub plastic: f64,
    pub dissipated: f64,
    /// Total variation of slider plastic rotation for deteriorating springs.
    pub cumulative: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct SpringTrial {
    pub state: SpringState,
    pub rotation: f64,
    pub moment: f64,
    pub tangent: f64,
}

impl Bilinear {
    pub fn valid(self) -> bool {
        self.k > 0.
            && self.k.is_finite()
            && self.yield_moment > 0.
            && self.yield_moment.is_finite()
            && (0.0..1.0).contains(&self.b)
    }

    /// Each trial is evaluated directly from the last accepted state.
    pub fn trial(self, committed: SpringState, rotation: f64) -> SpringTrial {
        let predictor = self.k * (rotation - committed.plastic);
        let mut state = committed;
        let mut tangent = self.k;
        let mut slider = predictor;
        if predictor.abs() > self.yield_moment {
            slider = self.yield_moment.copysign(predictor);
            state.plastic = rotation - slider / self.k;
            state.dissipated +=
                (1. - self.b) * self.yield_moment * (state.plastic - committed.plastic).abs();
            tangent *= self.b;
        }
        SpringTrial {
            state,
            rotation,
            tangent,
            moment: self.b * self.k * rotation + (1. - self.b) * slider,
        }
    }
}

/// Scalar loss of strength and stiffness driven by accumulated plastic
/// rotation. Capacity marks the start of the residual plateau, not failure.
#[derive(Clone, Copy, Debug)]
pub struct Deterioration {
    pub onset_rad: f64,
    pub capacity_rad: f64,
    pub residual_fraction: f64,
}

impl Deterioration {
    fn rate(self) -> f64 {
        (1. - self.residual_fraction) / (self.capacity_rad - self.onset_rad)
    }

    pub fn valid(self) -> bool {
        self.onset_rad >= 0.
            && self.capacity_rad > self.onset_rad
            && self.capacity_rad.is_finite()
            && self.residual_fraction > 0.
            && self.residual_fraction < 1.
            && self.rate().is_finite()
    }

    fn scale(self, z: f64) -> f64 {
        if z <= self.onset_rad {
            1.
        } else if z >= self.capacity_rad {
            self.residual_fraction
        } else {
            1. - (z - self.onset_rad) * self.rate()
        }
    }

    pub fn trial(self, law: Bilinear, committed: SpringState, rotation: f64) -> SpringTrial {
        let mut t = law.trial(committed, rotation);
        let delta = t.state.plastic - committed.plastic;
        let sign = 1_f64.copysign(delta);
        let z0 = committed.cumulative;
        let z = z0 + delta.abs();
        t.state.cumulative = z;
        let g = self.scale(z);
        t.tangent *= g;
        // Include the derivative of the multiplier on active plastic loading.
        // This can legitimately produce a negative tangent.
        if delta != 0. && z > self.onset_rad && z < self.capacity_rad {
            t.tangent -= sign * self.rate() * t.moment;
        }
        t.moment *= g;
        // Stored energy is g times the undamaged recoverable energy U.
        // Integrate g (1-b) Y dz - U dg exactly along a monotone increment,
        // splitting the plastic path at both ends of the degradation ramp.
        let start = z0.max(self.onset_rad);
        let end = z.min(self.capacity_rad);
        let y = law.yield_moment;
        let friction = (1. - law.b) * y;
        let loss = if end > start {
            let width = end - start;
            let mid = rotation - sign * (z - end + 0.5 * width);
            let mean_u =
                0.5 * (law.b * law.k * (mid * mid + width * width / 12.) + friction * (y / law.k));
            let area =
                (start - z0) + 0.5 * width * (self.scale(start) + self.scale(end)) + (z - end) * g;
            friction * area + self.rate() * width * mean_u
        } else {
            friction * delta.abs() * g
        };
        t.state.dissipated = committed.dissipated + loss;
        t
    }
}

/// Error-free TwoSum of the rounded increment and current component.
/// The tail is local to one attempt. Failed steps and restarts cannot reuse it.
#[inline]
pub fn add_correction(value: &mut f64, low: &mut f64, step: f64) {
    let delta = *low + step;
    let sum = *value + delta;
    let z = sum - *value;
    *low = (*value - (sum - z)) + (delta - z);
    *value = sum;
}
