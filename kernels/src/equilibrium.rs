//! Ordered, row-owned Newton residuals. Keep rounded products and sums
//! separate, except for the explicit product-error term in a compensated dot.
use crate::thread;
use mechanics::structure::{Bilinear, Deterioration, SpringState};

#[inline(always)]
unsafe fn dot(start: u32, end: u32, col: *const u32, weight: *const f64, q: *const f64) -> f64 {
    let mut sum = 0.;
    for p in start as usize..end as usize {
        sum += *q.add(*col.add(p) as usize) * *weight.add(p);
    }
    sum
}

/// Each chord and spring owns its trial. Only the caller can commit it.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_trials(
    count: u32,
    chords: u32,
    ptr: *const u32,
    col: *const u32,
    weight: *const f64,
    laws: *const [f64; 3],
    q: *const f64,
    deterioration: *const [f64; 3],
    prev: *const [f64; 3],
    force: *mut f64,
    trials: *mut [f64; 6],
) {
    let i = thread();
    if i >= count as usize {
        return;
    }
    let mid = *ptr.add(2 * i + 1);
    let x = dot(mid, *ptr.add(2 * i + 2), col, weight, q);
    let [k, yield_moment, b] = *laws.add(i);
    *force.add(i) = if i < chords as usize {
        k * dot(*ptr.add(2 * i), mid, col, weight, q) * x
    } else {
        let j = i - chords as usize;
        let [plastic, dissipated, cumulative] = *prev.add(j);
        let state = SpringState {
            plastic,
            dissipated,
            cumulative,
        };
        let law = Bilinear { k, yield_moment, b };
        let [onset_rad, capacity_rad, residual_fraction] = *deterioration.add(j);
        let t = if capacity_rad > 0. {
            Deterioration {
                onset_rad,
                capacity_rad,
                residual_fraction,
            }
            .trial(law, state, x)
        } else {
            law.trial(state, x)
        };
        *trials.add(j) = [
            t.state.plastic,
            t.state.dissipated,
            x,
            t.moment,
            t.tangent,
            t.state.cumulative,
        ];
        t.moment - k * x
    };
}

#[inline(always)]
unsafe fn error(a: f64, b: f64, product: f64, old: f64, sum: f64) -> f64 {
    let remainder: f64;
    core::arch::asm!("fma.rn.f64 {}, {}, {}, {};", out(reg64) remainder,
        in(reg64) a, in(reg64) b, in(reg64) -product, options(nomem,nostack,pure));
    let z = sum - old;
    (old - (sum - z)) + (product - z) + remainder
}

/// First accumulate the original CSC columns, then gather chord and hinge
/// forces in model order. No atomic sums, including at diaphragm masters.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_balance(
    n: u32,
    mode: u32,
    rtol: f64,
    ptr: *const u32,
    col: *const u32,
    weights: *const [f64; 3],
    q: *const f64,
    v: *const f64,
    a: *const f64,
    tail: *const [f64; 2],
    load: *const f64,
    forces: *const f64,
    internal: *mut f64,
    viscous: *mut f64,
    out: *mut f64,
) {
    let i = thread();
    if i >= n as usize {
        return;
    }
    let mut f = 0.;
    let mut d = 0.;
    let mut m = 0.;
    let mut low = 0.;
    let mut damping_low = 0.;
    let mut p = *ptr.add(i) as usize;
    let end = *ptr.add(i + 1) as usize;
    while p < end {
        let j = *col.add(p) as usize;
        if j >= n as usize {
            break;
        }
        let [k, c, mass] = *weights.add(p);
        let x = *q.add(j);
        let y = *v.add(j);
        let term = k * x;
        let sum = f + term;
        let ct = c * y;
        let ds = d + ct;
        if mode > 0 {
            low += error(k, x, term, f, sum);
            if mode == 2 {
                let [qa, vb] = *tail.add(j);
                low += k * qa;
                damping_low += error(c, y, ct, d, ds) + c * vb;
            }
        }
        f = sum;
        d = ds;
        m += mass * *a.add(j);
        p += 1;
    }
    if mode > 0 {
        f += low;
    }
    if mode == 2 {
        d += damping_low;
    }
    while p < end {
        f += *forces.add((*col.add(p) - n) as usize) * (*weights.add(p))[0];
        p += 1;
    }
    *internal.add(i) = f;
    *viscous.add(i) = d;
    let load = *load.add(i);
    let r = load - f - d - m;
    let scale = load.abs() + f.abs() + d.abs() + m.abs();
    *out.add(i) = r;
    *out.add(i + n as usize) = if r.is_finite() && scale.is_finite() && (*a.add(i)).is_finite() {
        r.abs() / (1e-7 + rtol * scale)
    } else {
        f64::NAN
    };
}

/// Each lane scans up to 64 rows, with adjacent lanes reading adjacent
/// equations. Infinity wins on any invalid row, including a NaN inertia.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_maxima(
    n: u32,
    lanes: u32,
    rows: *const f64,
    maxima: *mut [f64; 3],
) {
    let lane = thread();
    if lane >= lanes as usize {
        return;
    }
    let mut i = lane;
    let mut index = lane;
    let mut norm = 0_f64;
    let mut worst = 0_f64;
    while i < n as usize {
        let ratio = *rows.add(n as usize + i);
        if !ratio.is_finite() {
            worst = f64::INFINITY;
            index = i;
            break;
        }
        norm = norm.max((*rows.add(i)).abs());
        if ratio > worst {
            worst = ratio;
            index = i;
        }
        i += lanes as usize;
    }
    *maxima.add(lane) = [norm, worst, index as f64];
}

/// Mode 0 applies an ordinary correction. Mode 1 starts a new compensated
/// sequence, discarding any tails from a rejected or earlier attempt.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_increment(
    n: u32,
    mode: u32,
    velocity: f64,
    acceleration: f64,
    dq: *const f64,
    q: *mut f64,
    v: *mut f64,
    a: *mut f64,
    tail: *mut [f64; 2],
) {
    use mechanics::structure::add_correction;
    let i = thread();
    if i < n as usize {
        let step = *dq.add(i);
        if mode == 0 {
            *q.add(i) += step;
            *v.add(i) += velocity * step;
        } else {
            let t = &mut *tail.add(i);
            if mode == 1 {
                *t = [0.; 2];
            }
            add_correction(&mut *q.add(i), &mut t[0], step);
            add_correction(&mut *v.add(i), &mut t[1], velocity * step);
        }
        *a.add(i) += acceleration * step;
    }
}
