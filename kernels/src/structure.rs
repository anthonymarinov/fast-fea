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
    ptr: *const u32,
    col: *const u32,
    values: *const f64,
    x: *const f64,
    out: *mut f64,
) {
    let p = thread();
    let r = rank as usize;
    if p < if matrix != 0 { r * r } else { r } {
        let i = p % r;
        let j = p / r;
        let mut sum = if matrix != 0 && i == j { 1. } else { 0. };
        for k in *ptr.add(i)..*ptr.add(i + 1) {
            sum += *values.add(k as usize) * *x.add(j * n as usize + *col.add(k as usize) as usize);
        }
        *out.add(p) = sum;
    }
}

/// Recover the full correction x = y - H z.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_recover(
    n: u32,
    rank: u32,
    h: *const f64,
    z: *const f64,
    y: *mut f64,
) {
    let i = thread();
    if i < n as usize {
        let mut sum = 0.;
        for j in 0..rank as usize {
            sum += *h.add(j * n as usize + i) * *z.add(j);
        }
        *y.add(i) -= sum;
    }
}
