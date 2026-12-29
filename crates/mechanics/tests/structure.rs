use mechanics::{
    structure::{action, axial, Basis, Section, Stiffness},
    AXES, V, ZERO,
};

const B0: Section = Section {
    ea: 200e9 * 0.02,
    gj: 77e9 * 4e-5,
    eiy: 200e9 * 6e-5,
    eiz: 200e9 * 8e-5,
};

fn close(a: f64, b: f64, floor: f64) {
    assert!((a - b).abs() < floor + 1e-11 * b.abs(), "{a} != {b}");
}

// Independent elimination on the free 6x6 block of a clamped cantilever.
fn tip(k: &Stiffness, mut f: [f64; 6]) -> [f64; 12] {
    let mut a = *k;
    for i in 0..6 {
        let d = a[i + 6][i + 6];
        assert!(d > 0.);
        for j in 0..6 {
            if i == j {
                continue;
            }
            let t = a[j + 6][i + 6] / d;
            for m in 6..12 {
                a[j + 6][m] -= t * a[i + 6][m];
            }
            f[j] -= t * f[i];
        }
    }
    core::array::from_fn(|i| if i < 6 { 0. } else { f[i - 6] / a[i][i] })
}

#[test]
fn cantilever_and_section_axes() {
    let k = B0.elastic(3.).unwrap();
    let u = tip(&k, [0., 1e4, 0., 0., 0., 0.]);
    close(u[7], 0.005625, 1e-15);
    close(u[11], 0.0028125, 1e-15);
    let f = action(&k, &u);
    close(f[1], -1e4, 1e-9);
    close(f[5], -3e4, 1e-9);
    let u = tip(&k, [1700., 0., 2000., 23., 0., 0.]);
    close(u[6], 1700. * 3. / B0.ea, 1e-16);
    close(u[8], 2000. * 9. / B0.eiy, 1e-16);
    close(u[9], 23. * 3. / B0.gj, 1e-16);
    close(u[10], -2000. * 4.5 / B0.eiy, 1e-16);
    assert_eq!(axial(3., B0.ea).unwrap()[0], k[0]);
}

#[test]
fn rotated_beam_preserves_work_and_six_rigid_modes() {
    let d = V([2., -3., 4.]);
    let basis = Basis::new(ZERO, d, V([2., 5., -1.])).unwrap();
    let local = B0.elastic(basis.length).unwrap();
    let k = basis.stiffness(&local);
    for axis in AXES {
        for (translation, rotation) in [(axis, ZERO), (ZERO, axis)] {
            let mut u = [0.; 12];
            u[..3].copy_from_slice(&translation.0);
            u[3..6].copy_from_slice(&rotation.0);
            u[6..9].copy_from_slice(&(translation + rotation.cross(d)).0);
            u[9..12].copy_from_slice(&rotation.0);
            for f in action(&k, &u) {
                close(f, 0., 1e-6);
            }
        }
    }
    let u = core::array::from_fn(|i| 0.001 * (i * i) as f64);
    let f = action(&k, &u);
    let local_u = basis.to_local(u);
    let local_f = action(&local, &local_u);
    let expected = basis.to_global(local_f);
    for i in 0..12 {
        close(f[i], expected[i], 1e-8);
        for j in 0..12 {
            close(k[i][j], k[j][i], 1e-7);
        }
    }
    let work = |a: [f64; 12], b: [f64; 12]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    close(work(u, f), work(local_u, local_f), 1e-9);
    let du = core::array::from_fn(|i| (i as f64).sin());
    let energy = |t: f64| {
        let q = core::array::from_fn(|i| u[i] + t * du[i]);
        work(q, action(&k, &q)) / 2.
    };
    assert!(((energy(1e-5) - energy(-1e-5)) / 2e-5 - work(f, du)).abs() < 1e-3);
}

#[test]
fn reject_bad_members() {
    assert!(Basis::new(ZERO, ZERO, AXES[1]).is_err());
    assert!(Basis::new(ZERO, AXES[0], V([3., 1e-14, 0.])).is_err());
    assert!(Basis::new(ZERO, AXES[2], V([f64::NAN; 3])).is_err());
    assert!(B0.elastic(0.).is_err());
    assert!(Section { gj: -1., ..B0 }.elastic(3.).is_err());
    assert!(axial(3., f64::INFINITY).is_err());
}

#[test]
fn bilinear_trial_commit_reversal_and_dissipation() {
    use mechanics::structure::{Bilinear, SpringState};
    let law = Bilinear {
        k: 1000.,
        yield_moment: 10.,
        b: 0.1,
    };
    assert!(law.valid());
    assert!(!Bilinear { b: 1., ..law }.valid());
    let start = SpringState::default();
    let at_yield = law.trial(start, 0.01);
    close(at_yield.moment, 10., 1e-12);
    close(law.trial(start, 0.01 - 1e-8).tangent, 1000., 1e-12);
    close(law.trial(start, 0.01 + 1e-8).tangent, 100., 1e-12);
    let peak = law.trial(start, 0.03);
    close(peak.moment, 12., 1e-12);
    close(peak.state.dissipated, 0.18, 1e-12);
    let unload = law.trial(peak.state, 0.02);
    close(unload.moment, 2., 1e-12);
    assert_eq!(peak.state, unload.state);
    let reverse = law.trial(peak.state, -0.03);
    close(reverse.moment, -12., 1e-12);
    close(reverse.state.dissipated, 0.54, 1e-12);
    assert_eq!(law.trial(peak.state, 0.02), unload);
    for theta in [-0.03, 0.02, 0.05] {
        let eval = |angle| law.trial(peak.state, angle);
        let numerical = (eval(theta + 1e-7).moment - eval(theta - 1e-7).moment) / 2e-7;
        close(numerical, eval(theta).tangent, 1e-7);
    }
}

#[test]
fn cyclic_tangent_follows_plastic_loading_unloading_reversal_and_plateau() {
    use mechanics::structure::{Bilinear, Deterioration, SpringState};
    let law = Bilinear {
        k: 1000.,
        yield_moment: 10.,
        b: 0.02,
    };
    let d = Deterioration {
        onset_rad: 0.01,
        capacity_rad: 0.11,
        residual_fraction: 0.2,
    };
    assert!(d.valid());
    for (onset_rad, capacity_rad, residual_fraction) in [
        (-0.1, 0.2, 0.3),
        (0.1, 0.1, 0.2),
        (0., f64::INFINITY, 0.2),
        (0., 0.2, 0.),
        (0., 0.2, 1.),
        (0., 0.2, f64::NAN),
        (0., f64::from_bits(1), 0.1),
    ] {
        assert!(!Deterioration {
            onset_rad,
            capacity_rad,
            residual_fraction
        }
        .valid());
    }
    let start = SpringState::default();
    let first = d.trial(law, start, 0.045);
    close(first.state.cumulative, 0.035, 1e-15);
    assert!(first.tangent < 0.);
    for (s, theta) in [
        (start, 0.009),
        (start, 0.015),
        (start, 0.045),
        (first.state, 0.04),
        (first.state, -0.02),
        (first.state, -0.14),
    ] {
        let t = d.trial(law, s, theta);
        let fd =
            (d.trial(law, s, theta + 1e-7).moment - d.trial(law, s, theta - 1e-7).moment) / 2e-7;
        close(t.tangent, fd, 2e-7);
    }
    let rejected = d.trial(law, first.state, -0.14);
    close(
        rejected.moment,
        0.2 * law.trial(first.state, -0.14).moment,
        1e-14,
    );
    let unload = d.trial(law, first.state, 0.04);
    assert_eq!(unload.state, first.state);
    close(unload.tangent, 800., 1e-11);
    close(
        d.trial(law, first.state, -0.02).state.cumulative,
        0.08,
        1e-14,
    );
}

#[test]
fn cyclic_work_equals_recoverable_energy_plus_loss_across_both_knees() {
    use mechanics::structure::{Bilinear, Deterioration, SpringTrial};
    let d = Deterioration {
        onset_rad: 0.012,
        capacity_rad: 0.092,
        residual_fraction: 0.25,
    };
    for b in [0., 0.02, 0.61] {
        let law = Bilinear {
            k: 1000.,
            yield_moment: 10.,
            b,
        };
        for targets in [[0.14, 0.13, -0.18, 0.], [0.026, 0.02, -0.042, 0.061]] {
            let mut last = SpringTrial::default();
            let mut work = 0.;
            for end in targets {
                let t = d.trial(law, last.state, end);
                let mut fine = last;
                // Independent trapezoidal integral of moment along this excursion.
                for j in 1..=20000 {
                    let x = last.rotation + (end - last.rotation) * (j as f64 / 20000.);
                    let next = d.trial(law, fine.state, x);
                    work += 0.5 * (next.moment + fine.moment) * (x - fine.rotation);
                    assert!(next.state.dissipated >= fine.state.dissipated);
                    fine = next;
                }
                close(t.state.dissipated, fine.state.dissipated, 1e-10);
                close(t.state.cumulative, fine.state.cumulative, 1e-11);
                let g = 1. - 0.75 * ((t.state.cumulative - 0.012) / 0.08).clamp(0., 1.);
                let stored =
                    0.5 * g * law.k * (b * end * end + (1. - b) * (end - t.state.plastic).powi(2));
                close(work, stored + t.state.dissipated, 1e-7);
                last = t;
            }
        }
    }
}

#[test]
fn axial_moment_interaction_in_web_flange_and_limit_states() {
    use mechanics::structure::WideFlange;
    // Two flange forces of 500 kN each and a 270 kN web.
    let section = WideFlange {
        depth_m: 0.2,
        flange_width_m: 0.1,
        flange_thickness_m: 0.01,
        web_thickness_m: 0.006,
        flange_yield_pa: 500e6,
        web_yield_pa: 250e6,
    };
    close(section.plastic_moment(0.).unwrap(), 107150., 1e-9);
    close(section.plastic_moment(150000.).unwrap(), 103400., 1e-9);
    close(section.plastic_moment(270000.).unwrap(), 95000., 1e-9);
    // At 770 kN only the outer 5 mm of the tension flange is in tension.
    close(section.plastic_moment(770000.).unwrap(), 48750., 1e-9);
    let mut previous = f64::INFINITY;
    for p in (0..1270000).step_by(1000) {
        let m = section.plastic_moment(p as f64).unwrap();
        assert!(m < previous && m > 0.);
        previous = m;
    }
    for p in [-1., 1270000., 1270001., f64::INFINITY, f64::NAN] {
        assert_eq!(section.plastic_moment(p), None);
    }
    for bad in [
        WideFlange {
            depth_m: 0.02,
            ..section
        },
        WideFlange {
            flange_width_m: 0.001,
            ..section
        },
        WideFlange {
            web_yield_pa: 0.,
            ..section
        },
        WideFlange {
            web_thickness_m: f64::NAN,
            ..section
        },
    ] {
        assert_eq!(bad.plastic_moment(0.), None);
    }
}
