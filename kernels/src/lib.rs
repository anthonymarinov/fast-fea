#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
//! All pointers refer to disjoint device allocations unless an argument is read-only.
//! Each launched lane owns its indexed outputs. The host serializes kernels on one stream.
mod equilibrium;
mod structure;
use core::{arch::asm, slice::from_raw_parts};
use mechanics::{inverse, mv, Block, Grid, Material, EMPTY, V, ZERO};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { asm!("trap;", options(noreturn)) }
}

#[inline(always)]
fn thread() -> usize {
    let (lane, block, width): (u32, u32, u32);
    unsafe {
        asm!("mov.u32 {}, %tid.x;", out(reg32) lane,options(nomem,nostack));
        asm!("mov.u32 {}, %ctaid.x;", out(reg32) block,options(nomem,nostack));
        asm!("mov.u32 {}, %ntid.x;", out(reg32) width,options(nomem,nostack));
    }
    (block * width + lane) as usize
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn lift(g: Grid, u: *mut V, delta: f64) {
    let i = thread();
    if i < g.nodes() {
        *u.add(i) = *u.add(i) + g.lift(i) * delta;
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn state(
    g: Grid,
    u: *const V,
    states: *mut Material,
    metric: *mut f64,
) {
    let i = thread();
    if i < g.elements() {
        let m = g.state(i, from_raw_parts(u, g.nodes()));
        *states.add(i) = m;
        *metric.add(i) = m.j;
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn residual(
    g: Grid,
    states: *const Material,
    fraction: f64,
    force: *mut V,
    metric: *mut f64,
) {
    let i = thread();
    if i < g.nodes() {
        let f = g.assemble::<false>(i, from_raw_parts(states, g.elements()), fraction, &mut {
            EMPTY
        });
        *force.add(i) = f;
        *metric.add(i) = if g.fixed(i) { 0. } else { f.dot(f) };
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn linearize(
    g: Grid,
    states: *const Material,
    rows: *mut f64,
    diag: *mut Block,
) {
    let i = thread();
    if i < g.nodes() {
        let mut row = EMPTY;
        g.assemble::<true>(i, from_raw_parts(states, g.elements()), 0., &mut row);
        *diag.add(i) = inverse(row[0]);
        for (m, block) in row.iter().enumerate() {
            for (r, v) in block.iter().enumerate() {
                for k in 0..3 {
                    *rows.add(((m * 3 + r) * 3 + k) * g.nodes() + i) = v.0[k];
                }
            }
        }
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_start(
    g: Grid,
    force: *const V,
    diag: *const Block,
    r: *mut V,
    p: *mut V,
    dx: *mut V,
    metric: *mut f64,
) {
    let i = thread();
    if i < g.nodes() {
        let v = if g.fixed(i) {
            ZERO
        } else {
            *force.add(i) * -1.
        };
        let w = mv(*diag.add(i), v);
        *r.add(i) = v;
        *p.add(i) = w;
        *dx.add(i) = ZERO;
        *metric.add(i) = v.dot(w);
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_apply(
    g: Grid,
    rows: *const f64,
    p: *const V,
    ap: *mut V,
    metric: *mut f64,
) {
    let i = thread();
    if i < g.nodes() {
        let v = g.apply(i, from_raw_parts(p, g.nodes()), |j, m| {
            core::array::from_fn(|r| {
                V(core::array::from_fn(|k| {
                    *rows.add(((m * 3 + r) * 3 + k) * g.nodes() + j)
                }))
            })
        });
        *ap.add(i) = v;
        *metric.add(i) = v.dot(*p.add(i));
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_update(
    g: Grid,
    alpha: f64,
    ap: *const V,
    p: *const V,
    diag: *const Block,
    dx: *mut V,
    r: *mut V,
    z: *mut V,
    metric: *mut f64,
) {
    let i = thread();
    if i < g.nodes() {
        *dx.add(i) = *dx.add(i) + *p.add(i) * alpha;
        let v = *r.add(i) - *ap.add(i) * alpha;
        let w = mv(*diag.add(i), v);
        *r.add(i) = v;
        *z.add(i) = w;
        *metric.add(i) = v.dot(w);
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_direction(g: Grid, beta: f64, z: *const V, p: *mut V) {
    let i = thread();
    if i < g.nodes() {
        *p.add(i) = *z.add(i) + *p.add(i) * beta;
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn trial(
    g: Grid,
    alpha: f64,
    base: *const V,
    dx: *const V,
    u: *mut V,
) {
    let i = thread();
    if i < g.nodes() {
        *u.add(i) = *base.add(i) + *dx.add(i) * alpha;
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn energy(g: Grid, states: *const Material, metric: *mut f64) {
    let i = thread();
    if i < g.elements() {
        *metric.add(i) = (*states.add(i)).energy;
    }
}
// Warp reductions consume 256 FP64 values each. Only the final scalar crosses PCIe.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn reduce(n: u32, minimum: u32, src: *const f64, dst: *mut f64) {
    let t = thread();
    let lane = t % 32;
    let warp = t / 32;
    if warp * 256 >= n as usize {
        return;
    }
    let mut v = if minimum == 1 { f64::INFINITY } else { 0. };
    for j in 0..8 {
        let i = 256 * warp + 32 * j + lane;
        if i < n as usize {
            let val = *src.add(i);
            v = if minimum == 1 { v.min(val) } else { v + val };
        }
    }
    for step in [16u32, 8, 4, 2, 1] {
        let bits = v.to_bits();
        let (lo, hi): (u32, u32);
        asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32) lo,in(reg32) bits as u32,in(reg32) step,options(nomem,nostack));
        asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32) hi,in(reg32) (bits>>32) as u32,in(reg32) step,options(nomem,nostack));
        let w = f64::from_bits(((hi as u64) << 32) | lo as u64);
        v = if minimum == 1 { v.min(w) } else { v + w };
    }
    if lane == 0 {
        *dst.add(warp) = v;
    }
}

use mechanics::dynamics::{Element, Node, Step, Totals};

#[no_mangle]
pub unsafe extern "ptx-kernel" fn dynamic_init(
    g: Grid,
    density: f64,
    rate: f64,
    u: *mut V,
    nodes: *mut Node,
) {
    let i = thread();
    if i < g.nodes() {
        (*u.add(i), *nodes.add(i)) = g.initial(i, density, rate);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn dynamic_stress(
    g: Grid,
    first: u32,
    u: *const V,
    elements: *mut Element,
) {
    let e = thread();
    if e < g.elements() {
        g.update_element(
            e,
            from_raw_parts(u, g.nodes()),
            &mut *elements.add(e),
            first != 0,
        );
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn dynamic_advance(
    g: Grid,
    step: Step,
    elements: *const Element,
    u: *mut V,
    nodes: *mut Node,
    samples: *mut Totals,
) {
    let i = thread();
    if i < g.nodes() {
        let totals = g.advance_node(
            i,
            &mut *u.add(i),
            &mut *nodes.add(i),
            from_raw_parts(elements, g.elements()),
            step,
        );
        if step.sample != 0 {
            *samples.add(i) = totals;
        }
    }
}

// Adjacent lanes read adjacent nodes. Only the sampled histories need a reduction.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dynamic_reduce(
    count: u32,
    groups: u32,
    samples: *const Totals,
    partial: *mut Totals,
) {
    let i = thread();
    if i < groups as usize {
        let mut total = Totals::EMPTY;
        let mut j = i;
        while j < count as usize {
            total = total.combine(*samples.add(j));
            j += groups as usize;
        }
        *partial.add(i) = total;
    }
}

/// Expand a fixed CSC graph into the zeroed column-major cuSOLVER buffer.
/// Every graph entry owns a unique destination, including nonsymmetric slots.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn frame_scatter(
    count: u32,
    slots: *const u32,
    values: *const f64,
    dense: *mut f64,
) {
    let i = thread();
    if i < count as usize {
        *dense.add(*slots.add(i) as usize) = *values.add(i);
    }
}
