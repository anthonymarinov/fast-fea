mod common;
use common::{call, file, number, read_field, result, solve_field};
use serde_json::Value;
use std::f64::consts::PI;

fn motion(args: &[&str]) -> (Value, Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let velocity = file();
    let mut flags = vec![
        "--analysis",
        "transient",
        "--velocity-field",
        velocity.to_str().unwrap(),
    ];
    flags.extend_from_slice(args);
    let (report, u) = solve_field(&flags);
    (report, u, read_field(velocity))
}

fn close(value: f64, expected: f64, tol: f64) {
    assert!(
        (value - expected).abs() < tol,
        "{value:e} vs {expected:e}, tolerance {tol:e}"
    );
}

#[test]
fn finite_shear_matches_the_affine_history_and_consistent_end_time() {
    let (report, u, v) = motion(&[
        "--case",
        "patch",
        "--n",
        "5",
        "--duration",
        "0.75",
        "--dt",
        "0.02",
        "--density",
        "2",
        "--load",
        "0.3",
        "--sample-every",
        "11",
    ]);
    let h = report["history"].as_array().unwrap();
    assert_eq!(report["steps"], 38);
    assert_eq!(
        h.iter()
            .map(|f| f["step"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [0, 11, 22, 33, 38]
    );
    // Trapezoidal integration of x^2 over the nodal layers of a unit cube.
    let kinetic = 0.4f64.powi(2) * (1. / 3. + 1. / (6. * 25.));
    for f in h {
        let t = number(f, "time");
        let gamma = 0.4 * t;
        close(number(f, "kinetic_energy"), kinetic, 1e-13);
        close(number(f, "strain_energy"), 0.5 * gamma * gamma, 1e-13);
        close(number(f, "external_work"), 0.5 * gamma * gamma, 1e-13);
        close(f["reaction"][1].as_f64().unwrap(), gamma, 1e-13);
        close(f["probe_u"][1].as_f64().unwrap(), gamma * 0.4, 1e-13);
        close(number(f, "min_j"), 1., 1e-12);
    }
    assert_eq!(number(h.last().unwrap(), "time"), 0.75);
    assert_eq!(u.len(), 216);
    assert_eq!(v.len(), 216);
    for (i, (u, v)) in u.iter().zip(v).enumerate() {
        let x = (i % 6) as f64 / 5.;
        close(u[1], 0.3 * x, 1e-13);
        close(v[1], 0.4 * x, 1e-13);
        assert!(u[0].abs() + u[2].abs() + v[0].abs() + v[2].abs() < 1e-12);
    }
}

#[test]
fn guided_bar_frequency_energy_and_second_order_time_convergence() {
    let density: f64 = 1.7;
    let c = ((4. + 4. / 3.) / density).sqrt();
    let quarter = 0.5 / c;
    let n = 8.;
    // Exact semidiscrete frequency of the lumped axial mode in the small-strain limit.
    let omega_h = 2. * n * c * (PI / (2. * n)).sin();
    let mut previous = None;
    for steps in [16, 32, 64] {
        let r = result(&[
            "--analysis",
            "transient",
            "--case",
            "vibration",
            "--density",
            "1.7",
            "--n",
            "8",
            "--load",
            "0.0001",
            "--duration",
            &quarter.to_string(),
            "--steps",
            &steps.to_string(),
            "--sample-every",
            "1",
        ]);
        let h = r["history"].as_array().unwrap();
        let e0 = number(&h[0], "strain_energy");
        let last = h.last().unwrap();
        let x = last["probe_u"][0].as_f64().unwrap() / 1e-4;
        let error = (x - (omega_h * quarter).cos()).abs();
        let drift = h
            .iter()
            .map(|s| number(s, "energy_balance").abs() / e0)
            .fold(0., f64::max);
        assert!(error < 7e-4 && drift < 0.0025);
        assert!(number(last, "kinetic_energy") > 0.997 * e0);
        close(last["probe_v"][0].as_f64().unwrap(), -1e-4 * PI * c, 5e-6);
        if let Some((old_error, old_drift)) = previous {
            assert!((3.9..4.1).contains(&(old_error / error)));
            assert!((3.9..4.1).contains(&(old_drift / drift)));
        }
        previous = Some((error, drift));
    }
}

#[test]
fn guided_bar_converges_to_the_continuum_under_mesh_refinement() {
    let quarter = 0.5 / (4.0_f64 + 4. / 3.).sqrt();
    let mut last = None;
    for n in [4, 8, 16] {
        let r = result(&[
            "--analysis",
            "transient",
            "--case",
            "vibration",
            "--load",
            "0.0001",
            "--n",
            &n.to_string(),
            "--duration",
            &quarter.to_string(),
            "--steps",
            "64",
            "--sample-every",
            "64",
        ]);
        let error = r["history"][1]["probe_u"][0].as_f64().unwrap().abs() / 1e-4;
        if let Some(previous) = last {
            assert!((3.8..4.2).contains(&(previous / error)));
        }
        last = Some(error);
    }
}

#[test]
fn accelerating_end_reaction_and_work_include_lumped_boundary_inertia() {
    let report = result(&[
        "--analysis",
        "transient",
        "--case",
        "compression",
        "--n",
        "4",
        "--density",
        "2",
        "--load",
        "0.06",
        "--steps",
        "20",
        "--dt",
        "0.01",
        "--ramp-time",
        "0.1",
        "--sample-every",
        "1",
    ]);
    // After the first drift the interior is still at rest. Only the last
    // layer is strained, with uniform F = diag(stretch, 1, 1).
    let s: f64 = 0.1;
    let displacement = -0.06 * (10. * s.powi(3) - 15. * s.powi(4) + 6. * s.powi(5));
    let speed = -0.06 * 30. * s.powi(2) * (1. - s).powi(2) / 0.1;
    let acceleration = -0.06 * 60. * s * (1. - s) * (1. - 2. * s) / 0.01;
    let stretch = 1. + 4. * displacement;
    let traction =
        (2. / 3.) * stretch.powf(-5. / 3.) * (stretch * stretch - 1.) + 4. * (stretch - 1.);
    let end_mass = 2. / (2. * 4.);
    let frame = &report["history"][1];
    close(
        frame["reaction"][0].as_f64().unwrap(),
        traction + end_mass * acceleration,
        1e-12,
    );
    close(
        number(frame, "external_work"),
        0.5 * (traction * displacement + end_mass * speed * speed),
        1e-14,
    );
}

#[test]
fn driven_compression_holds_the_ends_and_balances_work() {
    let (r, u, v) = motion(&[
        "--case",
        "compression",
        "--n",
        "6",
        "--load",
        "0.06",
        "--dt",
        "0.00625",
        "--steps",
        "96",
        "--ramp-time",
        "0.3",
        "--sample-every",
        "12",
    ]);
    let h = r["history"].as_array().unwrap();
    let work = number(&h[4], "external_work");
    assert!(work > 0.);
    for frame in &h[4..] {
        close(number(frame, "external_work"), work, 1e-13);
        assert!(number(frame, "energy_balance").abs() < 0.001 * work);
    }
    assert!(number(&h[8], "kinetic_energy") > 0.005);
    for (i, (u, v)) in u.iter().zip(v).enumerate() {
        if i % 7 == 0 || i % 7 == 6 {
            let displacement = if i % 7 == 0 { 0. } else { -0.06 };
            assert_eq!(*u, [displacement, 0., 0.]);
            assert_eq!(v, [0.; 3]);
        }
    }
}

#[test]
fn stationary_cube_and_automatic_step_limit() {
    let (r, u, v) = motion(&["--n", "4", "--load", "0", "--duration", "0.5"]);
    assert!(number(&r, "dt") <= number(&r, "reference_dt_limit"));
    assert!(u.iter().chain(&v).all(|v| *v == [0.; 3]));
    for f in r["history"].as_array().unwrap() {
        assert_eq!(number(f, "kinetic_energy") + number(f, "strain_energy"), 0.);
        assert_eq!(number(f, "min_j"), 1.);
    }
}

#[test]
fn invalid_steps_and_inversions_are_rejected_before_export() {
    for args in [
        vec!["--density", "0"],
        vec!["--sample-every", "0"],
        vec!["--duration", "NaN"],
        vec!["--steps", "1", "--dt", "0.2"],
        vec!["--dt", "-0.01"],
        vec!["--steps", "10", "--dt", "0.01", "--duration", "0.1"],
        vec!["--case", "vibration", "--load", "0.9"],
        vec![
            "--case",
            "compression",
            "--load",
            "1.5",
            "--ramp-time",
            "0.01",
            "--sample-every",
            "1000",
        ],
        vec!["--case", "manufactured"],
    ] {
        let path = file();
        let mut flags = vec![
            "--analysis",
            "transient",
            "--n",
            "4",
            "--field",
            path.to_str().unwrap(),
        ];
        flags.extend(args);
        let output = call(&flags);
        assert!(!output.status.success() && !path.exists(), "{flags:?}");
    }
    assert!(!call(&["--case", "vibration"]).status.success());
    assert!(!call(&["--dt", "0.01"]).status.success());
}

#[test]
fn parallel_backends_match_full_fields_and_histories() {
    for case in ["vibration", "compression", "twist", "patch"] {
        let args = [
            "--case",
            case,
            "--n",
            "5",
            "--steps",
            "57",
            "--duration",
            "0.5",
            "--sample-every",
            "9",
            "--load",
            "0.03",
        ];
        let mut serial = args.to_vec();
        serial.extend(["--threads", "1"]);
        let (reference, u0, v0) = motion(&serial);
        for backend in [
            "cpu",
            #[cfg(feature = "cuda")]
            "cuda",
        ] {
            let mut flags = args.to_vec();
            flags.extend(["--backend", backend, "--threads", "4"]);
            let (r, u, v) = motion(&flags);
            assert_eq!(r["backend"], backend);
            assert_eq!((u.len(), v.len()), (u0.len(), v0.len()));
            for (a, b) in u.iter().chain(&v).zip(u0.iter().chain(&v0)) {
                for k in 0..3 {
                    close(a[k], b[k], 2e-11);
                }
            }
            let h = r["history"].as_array().unwrap();
            assert_eq!(h.len(), reference["history"].as_array().unwrap().len());
            for (i, frame) in h.iter().enumerate() {
                let target = &reference["history"][i];
                for key in [
                    "time",
                    "strain_energy",
                    "kinetic_energy",
                    "external_work",
                    "torque_x",
                    "min_j",
                ] {
                    close(number(frame, key), number(target, key), 1e-12);
                }
                for key in ["reaction", "probe_u", "probe_v"] {
                    for k in 0..3 {
                        close(
                            frame[key][k].as_f64().unwrap(),
                            target[key][k].as_f64().unwrap(),
                            2e-11,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn transient_twist_matches_independent_displacement_recurrence() {
    let oracle: Value =
        serde_json::from_str(include_str!("reference/transient-twist-n3.json")).unwrap();
    let (r, u, v) = motion(&[
        "--case",
        "twist",
        "--n",
        &oracle["n"].to_string(),
        "--steps",
        &oracle["steps"].to_string(),
        "--load",
        &oracle["load"].to_string(),
        "--duration",
        &oracle["duration"].to_string(),
        "--density",
        &oracle["density"].to_string(),
        "--ramp-time",
        &oracle["ramp_time"].to_string(),
    ]);
    for (name, values) in [("u", u), ("v", v)] {
        let expected = oracle[name].as_array().unwrap();
        assert_eq!(values.len(), expected.len());
        for (actual, reference) in values.iter().zip(expected) {
            for k in 0..3 {
                close(actual[k], reference[k].as_f64().unwrap(), 1e-12);
            }
        }
    }
    let last = r["history"].as_array().unwrap().last().unwrap();
    for key in ["kinetic_energy", "strain_energy"] {
        close(number(last, key), number(&oracle, key), 1e-12);
    }
    for k in 0..3 {
        close(
            last["reaction"][k].as_f64().unwrap(),
            oracle["reaction"][k].as_f64().unwrap(),
            1e-12,
        );
    }
}

#[test]
fn linear_grip_motion_reaches_the_prescribed_endpoint() {
    let (report, u, v) = motion(&[
        "--case",
        "compression",
        "--ramp",
        "linear",
        "--n",
        "4",
        "--duration",
        "0.5",
        "--steps",
        "50",
        "--load",
        "0.001",
    ]);
    for i in (4..125).step_by(5) {
        assert_eq!(u[i], [-0.001, 0., 0.]);
        assert_eq!(v[i], [-0.002, 0., 0.]);
    }
    let last = report["history"].as_array().unwrap().last().unwrap();
    assert_eq!(number(last, "time"), 0.5);
}

#[test]
#[ignore = "2,800 explicit steps on 1,053,696 tetrahedra"]
fn million_element_time_refinement() {
    fn change(coarse: &[[f64; 3]], fine: &[[f64; 3]]) -> f64 {
        assert_eq!((coarse.len(), fine.len()), (57usize.pow(3), 57usize.pow(3)));
        let mut difference = 0.;
        let mut norm = 0.;
        for (a, b) in coarse.iter().flatten().zip(fine.iter().flatten()) {
            difference += (a - b).powi(2);
            norm += b * b;
        }
        (difference / norm).sqrt()
    }

    let backend = if cfg!(feature = "cuda") {
        "cuda"
    } else {
        "cpu"
    };
    let mut fields = Vec::new();
    let mut balances = Vec::new();
    for steps in [400, 800, 1600] {
        let (r, u, v) = motion(&[
            "--backend",
            backend,
            "--threads",
            "8",
            "--case",
            "compression",
            "--n",
            "56",
            "--load",
            "0.06",
            "--ramp-time",
            "0.5",
            "--duration",
            "1",
            "--steps",
            &steps.to_string(),
            "--sample-every",
            &(steps / 100).to_string(),
        ]);
        let frames = r["history"].as_array().unwrap();
        assert_eq!(frames.len(), 101);
        let peak = frames
            .iter()
            .map(|f| number(f, "strain_energy") + number(f, "kinetic_energy"))
            .fold(0., f64::max);
        let imbalance = frames
            .iter()
            .map(|f| number(f, "energy_balance").abs())
            .fold(0., f64::max)
            / peak;
        println!("{backend} {steps} steps: peak imbalance / peak energy {imbalance:.6e}");
        assert!(imbalance < 6e-5);
        balances.push(imbalance);
        fields.push((u, v));
    }
    for pair in balances.windows(2) {
        assert!((3.8..4.2).contains(&(pair[0] / pair[1])));
    }
    let du = fields
        .windows(2)
        .map(|w| change(&w[0].0, &w[1].0))
        .collect::<Vec<_>>();
    let dv = fields
        .windows(2)
        .map(|w| change(&w[0].1, &w[1].1))
        .collect::<Vec<_>>();
    println!("Relative L2 changes in u {du:?} and v {dv:?}");
    assert!(du[0] < 7e-5 && (3.8..4.2).contains(&(du[0] / du[1])));
    assert!(dv[0] < 6e-4 && (3.4..4.4).contains(&(dv[0] / dv[1])));
}
