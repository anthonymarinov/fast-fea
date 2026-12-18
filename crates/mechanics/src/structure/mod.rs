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
