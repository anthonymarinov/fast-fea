#![no_std]
//! P1 total-Lagrangian mechanics on a Freudenthal triangulation of the unit cube.
use core::ops::{Add, Mul, Sub};

pub mod dynamics;
pub mod structure;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct V(pub [f64; 3]);
impl Add for V {
    type Output = Self;
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        V([self.0[0] + b.0[0], self.0[1] + b.0[1], self.0[2] + b.0[2]])
    }
}
impl Sub for V {
    type Output = Self;
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        self + b * -1.
    }
}
impl Mul<f64> for V {
    type Output = Self;
    #[inline(always)]
    fn mul(self, s: f64) -> Self {
        V([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }
}
impl V {
    #[inline(always)]
    pub fn dot(self, b: V) -> f64 {
        self.0[0] * b.0[0] + self.0[1] * b.0[1] + self.0[2] * b.0[2]
    }
    #[inline(always)]
    pub fn cross(self, b: V) -> V {
        let [x, y, z] = self.0;
        let [a, b, c] = b.0;
        V([y * c - z * b, z * a - x * c, x * b - y * a])
    }
}
pub const ZERO: V = V([0.; 3]);
pub const AXES: [V; 3] = [V([1., 0., 0.]), V([0., 1., 0.]), V([0., 0., 1.])];
const PERMS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

// Blocks use rows; deformation gradients below store columns.
pub type Block = [V; 3];
pub type Row = [Block; 8];
pub const EMPTY: Row = [[ZERO; 3]; 8];
#[inline(always)]
pub fn mv(b: Block, v: V) -> V {
    V([b[0].dot(v), b[1].dot(v), b[2].dot(v)])
}
#[inline(always)]
pub fn mtv(b: Block, v: V) -> V {
    b[0] * v.0[0] + b[1] * v.0[1] + b[2] * v.0[2]
}
pub fn inverse(b: Block) -> Block {
    // Only applied to the symmetric positive-definite diagonal blocks.
    let c = b[1].cross(b[2]);
    let scale = 1. / b[0].dot(c);
    [
        c * scale,
        b[2].cross(b[0]) * scale,
        b[0].cross(b[1]) * scale,
    ]
}

/// Constitutive state for a compressible neo-Hookean tetrahedron.
/// F and H = F^{-T} are stored by column. The first Piola stress is s F + q H.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Material {
    pub f: Block,
    pub h: Block,
    pub j: f64,
    pub energy: f64,
    pub s: f64,
    pub q: f64,
    pub c: f64,
}
impl Material {
    pub fn new(f: Block, mu: f64, bulk: f64) -> Self {
        let cof = f[1].cross(f[2]);
        let j = f[0].dot(cof);
        if !(j > 0. && j.is_finite()) {
            return Self {
                j: if j.is_finite() { j } else { f64::NEG_INFINITY },
                ..Self::default()
            };
        }
        let h = [
            cof * (1. / j),
            f[2].cross(f[0]) * (1. / j),
            f[0].cross(f[1]) * (1. / j),
        ];
        let i1 = f[0].dot(f[0]) + f[1].dot(f[1]) + f[2].dot(f[2]);
        let root = libm::cbrt(j);
        let s = mu / (root * root);
        Self {
            f,
            h,
            j,
            s,
            q: bulk * j * (j - 1.) - s * i1 / 3.,
            c: bulk * j * (2. * j - 1.) + 2. * s * i1 / 9.,
            energy: (s * i1 - 3. * mu + bulk * (j - 1.) * (j - 1.)) / 2.,
        }
    }
    pub fn stress(&self, g: V) -> V {
        mtv(self.f, g) * self.s + mtv(self.h, g) * self.q
    }
    #[inline(always)]
    pub fn projected(&self, g: V) -> [V; 2] {
        [mtv(self.f, g), mtv(self.h, g)]
    }
    /// Component (i,k) of the consistent 3x3 test/trial tangent block.
    #[inline(always)]
    pub fn entry(&self, gab: f64, [fa, ha]: [V; 2], [fb, hb]: [V; 2], i: usize, k: usize) -> f64 {
        (if i == k { self.s * gab } else { 0. })
            - (2. / 3.) * self.s * (fa.0[i] * hb.0[k] + ha.0[i] * fb.0[k])
            + self.c * ha.0[i] * hb.0[k]
            - self.q * hb.0[i] * ha.0[k]
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum Case {
    Twist,
    Compression,
    Patch,
    Manufactured,
    Vibration,
}
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Grid {
    pub n: u32,
    pub case: Case,
    pub mu: f64,
    pub bulk: f64,
    pub load: f64,
    pub cos_minus_one: f64,
    pub sin: f64,
}
impl Grid {
    pub fn side(self) -> usize {
        self.n as usize + 1
    }
    pub fn nodes(self) -> usize {
        self.side().pow(3)
    }
    pub fn elements(self) -> usize {
        6 * (self.n as usize).pow(3)
    }
    pub fn offset(self, mask: usize) -> usize {
        (mask & 1) + ((mask >> 1) & 1) * self.side() + ((mask >> 2) & 1) * self.side() * self.side()
    }
    pub fn coord(self, i: usize) -> [usize; 3] {
        let s = self.side();
        [i % s, (i / s) % s, i / (s * s)]
    }
    /// Moment about the x axis through the reference end-face center.
    pub fn torque_x(self, i: usize, u: V, force: V) -> f64 {
        let [_, y, z] = self.coord(i);
        let ry = y as f64 / self.n as f64 - 0.5 + u.0[1];
        let rz = z as f64 / self.n as f64 - 0.5 + u.0[2];
        ry * force.0[2] - rz * force.0[1]
    }
    pub fn fixed(self, i: usize) -> bool {
        let [x, y, z] = self.coord(i);
        let n = self.n as usize;
        x == 0
            || x == n
            || (matches!(self.case, Case::Patch | Case::Manufactured)
                && (y == 0 || y == n || z == 0 || z == n))
    }
    pub fn lift(self, i: usize) -> V {
        let [x, y, z] = self.coord(i).map(|a| a as f64 / self.n as f64);
        match self.case {
            Case::Twist => V([
                0.,
                x * (self.cos_minus_one * (y - 0.5) - self.sin * (z - 0.5)),
                x * (self.sin * (y - 0.5) + self.cos_minus_one * (z - 0.5)),
            ]),
            Case::Compression => V([-self.load * x, 0., 0.]),
            Case::Vibration => ZERO,
            Case::Patch | Case::Manufactured => {
                // Match every prescribed face and start the interior away from equilibrium.
                // This makes both verification cases exercise the nonlinear solve.
                let extension = 1. - 64. * x * (1. - x) * y * (1. - y) * z * (1. - z);
                let boundary = if matches!(self.case, Case::Patch) {
                    x
                } else {
                    x * x
                };
                V([0., self.load * boundary * extension, 0.])
            }
        }
    }
    pub fn state(self, e: usize, u: &[V]) -> Material {
        let n = self.n as usize;
        let cell = e / 6;
        let s = self.side();
        let mut id = cell % n + s * ((cell / n) % n + s * (cell / (n * n)));
        let mut f = AXES;
        for d in PERMS[e % 6] {
            let next = id + self.offset(1 << d);
            f[d] = f[d] + (u[next] - u[id]) * (n as f64);
            id = next;
        }
        Material::new(f, self.mu, self.bulk)
    }
    // Every tetrahedron is a chain of three unit grid edges. Its four prefix
    // masks identify both its nodes and its stencil slots.
    #[inline(always)]
    fn incident(self, i: usize, mut visit: impl FnMut(usize, usize, [usize; 4], [V; 4], usize)) {
        let n = self.n as usize;
        let [x, y, z] = self.coord(i);
        for (p, &[a, b, c]) in PERMS.iter().enumerate() {
            let masks = [0, 1 << a, (1 << a) | (1 << b), 7];
            let gs = [AXES[a] * -1., AXES[a] - AXES[b], AXES[b] - AXES[c], AXES[c]];
            for local in 0..4 {
                let mask = masks[local];
                let (mx, my, mz) = (mask & 1, (mask >> 1) & 1, (mask >> 2) & 1);
                if x < mx || y < my || z < mz || x - mx >= n || y - my >= n || z - mz >= n {
                    continue;
                }
                let ox = x - mx;
                let cell = ox + n * (y - my + n * (z - mz));
                visit(6 * cell + p, local, masks, gs, ox);
            }
        }
    }
    // Each worker owns one nodal row.
    #[inline(always)]
    pub fn assemble<const TANGENT: bool>(
        self,
        i: usize,
        states: &[Material],
        load_fraction: f64,
        row: &mut Row,
    ) -> V {
        let n = self.n as usize;
        let x = self.coord(i)[0];
        let mut force = ZERO;
        self.incident(i, |e, local, masks, gs, ox| {
            let m = &states[e];
            let ga = gs[local];
            if TANGENT {
                let a = m.projected(ga);
                for next in local..4 {
                    let gb = gs[next];
                    let b = m.projected(gb);
                    let block = &mut row[masks[next] ^ masks[local]];
                    for (r, v) in block.iter_mut().enumerate() {
                        for (k, value) in v.0.iter_mut().enumerate() {
                            *value += m.entry(ga.dot(gb), a, b, r, k) / (6. * n as f64);
                        }
                    }
                }
            } else {
                force = force + m.stress(ga) * (1. / (6. * (n * n) as f64));
                if matches!(self.case, Case::Manufactured) {
                    // Exact integral of N_i times the affine body force for u_y=A*x^2.
                    let amp = self.load * load_fraction;
                    let sum_x = 4 * ox + masks.iter().map(|m| m & 1).sum::<usize>();
                    let weighted_x = (sum_x + x) as f64 / (5. * n as f64);
                    let body = V([
                        8. / 3. * self.mu * amp * amp * weighted_x,
                        -2. * self.mu * amp,
                        0.,
                    ]);
                    force = force - body * (1. / (24. * (n * n * n) as f64));
                }
            }
        });
        force
    }
    #[inline(always)]
    pub fn apply(self, i: usize, p: &[V], read: impl Fn(usize, usize) -> Block) -> V {
        if self.fixed(i) {
            return ZERO;
        }
        let mut out = mv(read(i, 0), p[i]);
        for mask in 1..8 {
            let off = self.offset(mask);
            if i + off < p.len() {
                out = out + mv(read(i, mask), p[i + off]);
            }
            if i >= off {
                out = out + mtv(read(i - off, mask), p[i - off]);
            }
        }
        out
    }
}
