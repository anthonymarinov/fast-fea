//! For a tangent A = A0 + E B, E selects the rows that can change. The
//! columns of H = solve(A0, E) stay on the device for the whole step size.
use crate::thread;

/// Initialize the selected unit vectors as a column-major dense RHS.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_select(n: u32, rank: u32, rows: *const u32, h: *mut f64) {
    let j = thread();
    if j < rank as usize {
        *h.add(j * n as usize + *rows.add(j) as usize) = 1.;
    }
}

// For a short vector, gather the pivoted right-hand side directly.
// Trace each destination back through the swaps in reverse order.
#[inline(always)]
unsafe fn projection_source(
    mode: u32,
    mut source: u32,
    rank: u32,
    pivots: *const i32,
) -> Option<u32> {
    if mode == 2 {
        for k in (0..rank).rev() {
            let other = (*pivots.add(k as usize) as u32).wrapping_sub(1);
            if other < k || other >= rank {
                return None;
            }
            source = if source == k {
                other
            } else if source == other {
                k
            } else {
                source
            };
        }
    }
    Some(source)
}

/// Multiply sparse B by either H (forming I + B H) or a single vector y.
/// Each destination has one writer and a reproducible accumulation order.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_project(
    n: u32,
    rank: u32,
    mode: u32,
    active: *const u32,
    ptr: *const u32,
    col: *const u32,
    values: *const f64,
    x: *const f64,
    pivots: *const i32,
    out: *mut f64,
) {
    let p = thread() / 32;
    let r = rank as usize;
    if p < if mode == 1 { r * r } else { r } {
        let i = p % r;
        let j = p / r;
        let Some(source) = projection_source(mode, i as u32, rank, pivots) else {
            if thread() % 32 == 0 {
                *out.add(p) = f64::NAN;
            }
            return;
        };
        let row = *active.add(source as usize) as usize;
        let column = if mode == 1 {
            *active.add(j) as usize
        } else {
            0
        };
        let sum = warp_dot(row, ptr, col, values, x.add(column * n as usize));
        if thread() % 32 == 0 {
            *out.add(p) = if mode == 1 && i == j { 1. + sum } else { sum };
        }
    }
}

/// For short rows, one thread evaluates an entry instead of a warp.
/// Match the butterfly order of warp_dot with eight occupied lanes.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_project_short(
    n: u32,
    rank: u32,
    active: *const u32,
    ptr: *const u32,
    col: *const u32,
    values: *const f64,
    x: *const f64,
    out: *mut f64,
) {
    let p = thread();
    let r = rank as usize;
    if p >= r * r {
        return;
    }
    let i = p % r;
    let j = p / r;
    let row = *active.add(i) as usize;
    let input = x.add(*active.add(j) as usize * n as usize);
    let start = *ptr.add(row) as usize;
    let end = *ptr.add(row + 1) as usize;
    let term = |offset: usize| {
        let k = start + offset;
        if k < end {
            *values.add(k) * *input.add(*col.add(k) as usize)
        } else {
            0.
        }
    };
    let even = (term(0) + term(4)) + (term(2) + term(6));
    let odd = (term(1) + term(5)) + (term(3) + term(7));
    let sum = even + odd;
    *out.add(p) = if i == j { 1. + sum } else { sum };
}

/// Expand the compact solution into a zeroed vector of influence weights.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_expand(
    count: u32,
    paired: u32,
    active: *const u32,
    z: *const f64,
    out: *mut f64,
) {
    let i = thread();
    if i < count as usize {
        if paired != 0 {
            *out.add(*active.add(2 * i) as usize) = *z.add(i);
            *out.add(*active.add(2 * i + 1) as usize) = -*z.add(i);
        } else {
            *out.add(*active.add(i) as usize) = *z.add(i);
        }
    }
}

/// For each hinge let Q_i be the difference between its two unit loads.
/// Form I + D Q^T A0^-1 Q or D Q^T y using the same influence matrix
/// as full Newton. The signed change D may be negative or very small.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_hinges(
    n: u32,
    count: u32,
    mode: u32,
    pivots: *const i32,
    ids: *const u32,
    pairs: *const u32,
    delta: *const f64,
    x: *const f64,
    out: *mut f64,
) {
    let p = thread();
    let r = count as usize;
    if p >= if mode == 1 { r * r } else { r } {
        return;
    }
    let Some(source) = projection_source(mode, (p % r) as u32, count, pivots) else {
        *out.add(p) = f64::NAN;
        return;
    };
    let i = source as usize;
    let a = *ids.add(*pairs.add(2 * i) as usize) as usize;
    let b = *ids.add(*pairs.add(2 * i + 1) as usize) as usize;
    if mode == 1 {
        let j = p / r;
        let left = x.add(n as usize * *pairs.add(2 * j) as usize);
        let right = x.add(n as usize * *pairs.add(2 * j + 1) as usize);
        let jump = (*left.add(a) - *left.add(b)) - (*right.add(a) - *right.add(b));
        *out.add(p) = if i == j { 1. } else { 0. } + *delta.add(i) * jump;
    } else {
        *out.add(p) = *delta.add(i) * (*x.add(a) - *x.add(b));
    }
}

/// A whole warp visits one sparse row. The guard at each call site is
/// uniform within a warp so every lane participates in every shuffle.
#[inline(always)]
unsafe fn warp_dot(
    i: usize,
    ptr: *const u32,
    col: *const u32,
    values: *const f64,
    x: *const f64,
) -> f64 {
    let mut k = *ptr.add(i) as usize + thread() % 32;
    let end = *ptr.add(i + 1) as usize;
    let mut v = 0.;
    while k < end {
        v += *values.add(k) * *x.add(*col.add(k) as usize);
        k += 32;
    }
    warp_sum(v)
}

#[inline(always)]
unsafe fn warp_sum(mut v: f64) -> f64 {
    use core::arch::asm;
    for step in [16u32, 8, 4, 2, 1] {
        let bits = v.to_bits();
        let (lo, hi): (u32, u32);
        asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32) lo,in(reg32) bits as u32,in(reg32) step,options(nomem,nostack));
        asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32) hi,in(reg32) (bits>>32) as u32,in(reg32) step,options(nomem,nostack));
        v += f64::from_bits(((hi as u64) << 32) | lo as u64);
    }
    v
}

/// One warp handles a row, optionally reusing its coefficients for a tile
/// of columns. Couplings subtract from one existing right-hand side entry.
/// Every lane participates in every shuffle, including the last column tile.
#[inline(always)]
unsafe fn block_rows<const TILE: usize, const ADD: bool>(
    n: u32,
    start: u32,
    rows: u32,
    cols: u32,
    target: *const u32,
    ptr: *const u32,
    col: *const u32,
    values: *const f64,
    x: *const f64,
    out: *mut f64,
) {
    let row = thread() / 32;
    let lane = thread() % 32;
    if row >= rows as usize {
        return;
    }
    let tile: u32;
    core::arch::asm!("mov.u32 {}, %ctaid.y;", out(reg32) tile, options(nomem, nostack));
    let base = tile as usize * TILE;
    let i = start as usize + row;
    let dest = *target.add(i) as usize;
    let mut v = [0.; TILE];
    let len = cols as usize;
    let n = n as usize;
    // Keep lane zero for the implicit unit coefficient on the load.
    // The first stored coupling thus belongs to lane one.
    let offset = if ADD { (lane + 31) % 32 } else { lane };
    if ADD && lane == 0 {
        for (r, sum) in v.iter_mut().enumerate() {
            if TILE == 1 || base + r < len {
                *sum = *out.add((base + r) * n + dest);
            }
        }
    }
    let mut p = *ptr.add(i) as usize + offset;
    let end = *ptr.add(i + 1) as usize;
    while p < end {
        let w = *values.add(p);
        let j = *col.add(p) as usize;
        for (r, sum) in v.iter_mut().enumerate() {
            if TILE == 1 || base + r < len {
                *sum += w * *x.add((base + r) * n + j);
            }
        }
        p += 32;
    }
    for (r, sum) in v.iter().enumerate() {
        let value = warp_sum(*sum);
        if lane == 0 && (TILE == 1 || base + r < len) {
            *out.add((base + r) * n + dest) = value;
        }
    }
}

// The single-vector path has no per-column bounds checks. The host
// dispatches the four-column path only for multiple right-hand sides.
macro_rules! row_kernel {
    ($name:ident, $tile:literal, $add:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            n: u32,
            start: u32,
            rows: u32,
            cols: u32,
            target: *const u32,
            ptr: *const u32,
            col: *const u32,
            values: *const f64,
            x: *const f64,
            out: *mut f64,
        ) {
            block_rows::<$tile, $add>(n, start, rows, cols, target, ptr, col, values, x, out);
        }
    };
}

row_kernel!(frame_rows, 1, false);
row_kernel!(frame_coupling, 1, true);
row_kernel!(frame_rows_many, 4, false);
row_kernel!(frame_coupling_many, 4, true);
