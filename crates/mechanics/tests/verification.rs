use mechanics::{Case, Grid, Material, AXES, EMPTY, V, ZERO};

fn check(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual:e} expected {expected:e}, tolerance {tol:e}"
    );
}
fn grid(n: u32) -> Grid {
    Grid {
        n,
        case: Case::Twist,
        load: 0.5,
        mu: 1.3,
        bulk: 3.7,
        sin: 0.5f64.sin(),
        cos_minus_one: 0.5f64.cos() - 1.,
    }
}

#[test]
fn hydrostatic_energy_and_pressure() {
    for a in [0.7, 1., 1.4] {
        let f = AXES.map(|v| v * a);
        let m = Material::new(f, 1.2, 5.);
        let j = a.powi(3);
        check(m.energy, 2.5 * (j - 1.).powi(2), 3e-14);
        for (k, g) in AXES.iter().enumerate() {
            let err = m.stress(*g) - AXES[k] * (5. * (j - 1.) * a * a);
            check(err.dot(err).sqrt(), 0., 2e-14);
        }
    }
}
#[test]
fn objectivity_and_inverted_state() {
    let f = [
        V([1.1, 0.15, -0.04]),
        V([0.02, 0.92, -0.16]),
        V([0.09, 0.1, 1.04]),
    ];
    let (s, c) = 0.71f64.sin_cos();
    let rotate = |V([x, y, z])| V([c * x - s * y, s * x + c * y, z]);
    let a = Material::new(f, 1.2, 3.);
    let b = Material::new(f.map(rotate), 1.2, 3.);
    check(a.energy, b.energy, 2e-15);
    for g in AXES {
        let d = b.stress(g) - rotate(a.stress(g));
        check(d.dot(d).sqrt(), 0., 2e-15);
    }
    assert!(Material::new([AXES[0] * -1., AXES[1], AXES[2]], 1., 4.).j < 0.);
}

#[test]
fn stress_is_energy_gradient_and_tangent_is_stress_gradient() {
    let f = [
        V([0.89, 0.17, 0.06]),
        V([0.19, 1.11, -0.08]),
        V([-0.09, 0.15, 0.96]),
    ];
    let m = Material::new(f, 1.3, 4.2);
    let eps = 1e-6;
    for (b, gb) in AXES.iter().copied().enumerate() {
        for k in 0..3 {
            let mut fp = f;
            let mut fm = f;
            fp[b].0[k] += eps;
            fm[b].0[k] -= eps;
            let p = Material::new(fp, 1.3, 4.2);
            let q = Material::new(fm, 1.3, 4.2);
            check((p.energy - q.energy) / (2. * eps), m.stress(gb).0[k], 1e-9);
            for ga in AXES {
                let derivative = (p.stress(ga) - q.stress(ga)) * (0.5 / eps);
                for (i, &expected) in derivative.0.iter().enumerate() {
                    let tangent = m.entry(ga.dot(gb), m.projected(ga), m.projected(gb), i, k);
                    check(tangent, expected, 2e-9);
                }
            }
        }
    }
}

#[test]
fn assembled_stencil_differentiates_internal_forces_and_energy() {
    let g = grid(4);
    let u: Vec<_> = (0..g.nodes()).map(|i| g.lift(i) * 0.47).collect();
    let direction: Vec<_> = (0..g.nodes())
        .map(|i| {
            if g.fixed(i) {
                return ZERO;
            }
            V(core::array::from_fn(|k| {
                ((i * 7 + k * 3) as f64).sin() * 0.02
            }))
        })
        .collect();
    let states = |v: &[V]| (0..g.elements()).map(|e| g.state(e, v)).collect::<Vec<_>>();
    let s = states(&u);
    let force = |i, s: &[Material]| g.assemble::<false>(i, s, 1., &mut { EMPTY });
    let rows: Vec<_> = (0..g.nodes())
        .map(|i| {
            let mut row = EMPTY;
            g.assemble::<true>(i, &s, 0., &mut row);
            row
        })
        .collect();
    let eps = 1e-5;
    let perturb = |h: f64| {
        u.iter()
            .zip(&direction)
            .map(|(a, b)| *a + *b * h)
            .collect::<Vec<_>>()
    };
    let plus = states(&perturb(eps));
    let minus = states(&perturb(-eps));
    let e = |s: &[Material]| s.iter().map(|m| m.energy).sum::<f64>() / s.len() as f64;
    let mut work = 0.;
    for (i, &v) in direction.iter().enumerate() {
        if g.fixed(i) {
            continue;
        }
        work += v.dot(force(i, &s));
        let fd = (force(i, &plus) - force(i, &minus)) * (0.5 / eps);
        let exact = g.apply(i, &direction, |j, m| rows[j][m]);
        let diff = exact - fd;
        check(diff.dot(diff).sqrt(), 0., 3e-11);
    }
    check(work, (e(&plus) - e(&minus)) / (2. * eps), 1e-10);
}
