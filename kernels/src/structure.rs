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

/// Multiply sparse B by either H (forming I + B H) or a single vector y.
/// Each destination has one writer and a reproducible accumulation order.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_project(
    n: u32,
    rank: u32,
    matrix: u32,
    active: *const u32,
    ptr: *const u32,
    col: *const u32,
    values: *const f64,
    x: *const f64,
    out: *mut f64,
) {
    let p = thread() / 32;
    let r = rank as usize;
    if p < if matrix != 0 { r * r } else { r } {
        let i = p % r;
        let j = p / r;
        let row = *active.add(i) as usize;
        let column = if matrix != 0 {
            *active.add(j) as usize
        } else {
            0
        };
        let sum = warp_dot(row, ptr, col, values, x.add(column * n as usize));
        if thread() % 32 == 0 {
            *out.add(p) = if matrix != 0 && i == j { 1. + sum } else { sum };
        }
    }
}

/// Expand the compact solution into a zeroed vector of influence weights.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_expand(
    count: u32,
    active: *const u32,
    z: *const f64,
    out: *mut f64,
) {
    let i = thread();
    if i < count as usize {
        *out.add(*active.add(i) as usize) = *z.add(i);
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

/// Apply one stage of a blocked triangular solve to one or many RHS.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_rows(
    n: u32,
    start: u32,
    rows: u32,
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
    let j: u32;
    core::arch::asm!("mov.u32 {}, %ctaid.y;", out(reg32) j, options(nomem, nostack));
    let base = (n * j) as usize;
    let i = start as usize + row;
    let sum = warp_dot(i, ptr, col, values, x.add(base));
    if lane == 0 {
        *out.add(base + *target.add(i) as usize) = sum;
    }
}
