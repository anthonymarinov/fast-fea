use serde_json::Value;
use std::{
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};
static FILE_ID: AtomicUsize = AtomicUsize::new(0);
fn file() -> PathBuf {
    std::env::temp_dir().join(format!(
        "fast-fea-test-{}-{}",
        std::process::id(),
        FILE_ID.fetch_add(1, Ordering::Relaxed)
    ))
}
fn call(args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_fast-fea"));
    if !args.contains(&"--threads") {
        cmd.args(["--threads", "2"]);
    }
    cmd.args(args).output().unwrap()
}
fn result(args: &[&str]) -> Value {
    let out = call(args);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}
fn solve_field(args: &[&str]) -> (Value, Vec<[f64; 3]>) {
    let path = file();
    let mut full = args.to_vec();
    full.extend(["--field", path.to_str().unwrap()]);
    let result = result(&full);
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let u = text
        .lines()
        .map(|l| {
            l.split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        })
        .collect();
    (result, u)
}
fn number(v: &Value, key: &str) -> f64 {
    v[key].as_f64().unwrap()
}
#[test]
fn finite_simple_shear_patch_and_unloaded_cube() {
    for load in ["0.35", "0"] {
        let (r, u) = solve_field(&[
            "--case", "patch", "--n", "5", "--load", load, "--tol", "1e-11",
        ]);
        let a: f64 = load.parse().unwrap();
        assert!((number(&r, "energy") - a * a / 2.).abs() < 1e-14);
        for (i, v) in u.iter().enumerate() {
            let y = a * (i % 6) as f64 / 5.;
            assert!(v[0].abs() + v[2].abs() + (v[1] - y).abs() < 1e-10);
        }
        for step in r["steps"].as_array().unwrap() {
            assert!(number(step, "residual") < 2.01e-12);
        }
    }
}
#[test]
fn support_balance_and_increment_independence() {
    let (r, u) = solve_field(&[
        "--case", "twist", "--n", "6", "--steps", "1", "--tol", "1e-10",
    ]);
    let (_, v) = solve_field(&[
        "--case", "twist", "--n", "6", "--steps", "4", "--tol", "1e-10",
    ]);
    let diff = u
        .iter()
        .zip(v)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0., f64::max);
    assert!(diff < 1e-10);
    for k in 0..3 {
        assert!(
            (r["reaction"][k].as_f64().unwrap() + r["left_reaction"][k].as_f64().unwrap()).abs()
                < 5e-10
        );
    }
    assert!(number(&r, "torque_x") > 0.);
}
#[test]
fn failed_solve_exits_nonzero_without_writing_a_field() {
    for args in [
        vec!["--case", "compression", "--load", "1.1"],
        vec!["--max-cg", "1"],
        vec!["--max-newton", "1"],
    ] {
        let path = file();
        let mut flags = vec!["--n", "4", "--field", path.to_str().unwrap()];
        flags.extend(args);
        let out = call(&flags);
        assert!(!out.status.success());
        assert!(!path.exists());
    }
}
#[cfg(feature = "cuda")]
#[test]
fn cuda_matches_every_cpu_displacement() {
    for case in ["compression", "twist", "manufactured"] {
        let (r, u) = solve_field(&["--case", case, "--n", "7", "--tol", "1e-10"]);
        let (s, v) = solve_field(&[
            "--case",
            case,
            "--n",
            "7",
            "--tol",
            "1e-10",
            "--backend",
            "cuda",
        ]);
        assert_eq!(s["backend"], "cuda");
        for (a, b) in u.iter().zip(v) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 2e-11);
            }
        }
        assert!((number(&r, "energy") - number(&s, "energy")).abs() < 1e-12);
    }
}

// The Duffy transform maps a tensor Gauss rule to a tetrahedron. Four points
// per axis integrate the squared quadratic displacement error exactly.
fn manufactured_errors(n: usize) -> (f64, f64) {
    let n_text = n.to_string();
    let (report, u) = solve_field(&[
        "--case",
        "manufactured",
        "--n",
        &n_text,
        "--steps",
        "1",
        "--tol",
        "1e-10",
    ]);
    assert!(report["steps"][0]["newton"].as_u64().unwrap() > 0);
    let points = [
        0.0694318442029737,
        0.330009478207572,
        0.669990521792428,
        0.930568155797026,
    ];
    let weights = [
        0.173927422568727,
        0.326072577431273,
        0.326072577431273,
        0.173927422568727,
    ];
    let mut rule = Vec::new();
    for (i, &r) in points.iter().enumerate() {
        for (j, &s) in points.iter().enumerate() {
            for (k, &t) in points.iter().enumerate() {
                rule.push((
                    [1. - r, r * (1. - s), r * s * (1. - t), r * s * t],
                    6. * r * r * s * weights[i] * weights[j] * weights[k],
                ));
            }
        }
    }
    let mut l2 = 0.;
    let mut h1 = 0.;
    let side = n + 1;
    let strides = [1, side, side * side];
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                for perm in [
                    [0, 1, 2],
                    [0, 2, 1],
                    [1, 0, 2],
                    [1, 2, 0],
                    [2, 0, 1],
                    [2, 1, 0],
                ] {
                    let mut ids = [x + side * (y + side * z); 4];
                    let mut gradient = [[0.; 3]; 3];
                    for (j, d) in perm.into_iter().enumerate() {
                        ids[j + 1] = ids[j] + strides[d];
                        for k in 0..3 {
                            gradient[d][k] = (u[ids[j + 1]][k] - u[ids[j]][k]) * n as f64;
                        }
                    }
                    let mut grad_other = 0.;
                    for (d, col) in gradient.iter().enumerate() {
                        for (k, v) in col.iter().enumerate() {
                            if (d, k) != (0, 1) {
                                grad_other += v * v;
                            }
                        }
                    }
                    for (lambda, weight) in &rule {
                        let mut at = 0.;
                        let mut v = [0.; 3];
                        for j in 0..4 {
                            at += lambda[j] * (ids[j] % side) as f64 / n as f64;
                            for k in 0..3 {
                                v[k] += lambda[j] * u[ids[j]][k];
                            }
                        }
                        v[1] -= 0.2 * at * at;
                        l2 += weight * v.iter().map(|x| x * x).sum::<f64>();
                        h1 += weight * (grad_other + (gradient[0][1] - 0.4 * at).powi(2));
                    }
                }
            }
        }
    }
    let elements = 6 * n.pow(3);
    ((l2 / elements as f64).sqrt(), (h1 / elements as f64).sqrt())
}
#[test]
fn manufactured_nonlinear_solution_converges_under_refinement() {
    let mut last = None;
    for n in [4, 8, 16] {
        let (l2, h1) = manufactured_errors(n);
        println!("n={n} L2={l2:.6e} H1_seminorm={h1:.6e}");
        if let Some((a, b)) = last {
            assert!(
                a / l2 > 3.7 && a / l2 < 4.3,
                "unexpected displacement refinement ratio {}",
                a / l2
            );
            assert!(
                b / h1 > 1.9 && b / h1 < 2.1,
                "unexpected gradient refinement ratio {}",
                b / h1
            );
        }
        last = Some((l2, h1));
    }
}

#[test]
fn line_search_recovers_on_large_compression() {
    let r = result(&[
        "--case",
        "compression",
        "--load",
        "0.45",
        "--n",
        "5",
        "--steps",
        "1",
    ]);
    let step = &r["steps"][0];
    assert!(step["backtracks"].as_u64().unwrap() > 0);
    assert!(number(step, "min_j") > 0. && number(step, "residual") <= 2e-9);
    assert!(r["reaction"][0].as_f64().unwrap() < 0.);
}

#[test]
fn serial_and_parallel_recover_the_same_field() {
    let (_, a) = solve_field(&["--threads", "1", "--case", "compression", "--n", "8"]);
    let (_, b) = solve_field(&["--threads", "4", "--case", "compression", "--n", "8"]);
    for (a, b) in a.iter().zip(b) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 2e-11);
        }
    }
}

#[test]
fn matches_independent_ngsolve_reference_fields() {
    let fixture: Value = serde_json::from_str(include_str!("reference/ngsolve-n4.json")).unwrap();
    for (case, oracle) in fixture["cases"].as_object().unwrap() {
        let (r, u) = solve_field(&[
            "--case",
            case,
            "--n",
            &fixture["n"].to_string(),
            "--steps",
            &fixture["steps"].to_string(),
            "--mu",
            &fixture["mu"].to_string(),
            "--bulk",
            &fixture["bulk"].to_string(),
            "--load",
            &oracle["load"].to_string(),
            "--tol",
            "1e-11",
        ]);
        let expected = oracle["u"].as_array().unwrap();
        assert_eq!(u.len(), expected.len());
        for (i, (v, w)) in u.iter().zip(expected).enumerate() {
            for (k, &val) in v.iter().enumerate() {
                assert!(
                    (val - w[k].as_f64().unwrap()).abs() < 2e-10,
                    "{case} node {i} component {k}"
                );
            }
        }
        assert!((number(&r, "energy") - number(oracle, "energy")).abs() < 1e-12);
        for k in 0..3 {
            assert!(
                (r["reaction"][k].as_f64().unwrap() - oracle["reaction"][k].as_f64().unwrap())
                    .abs()
                    < 5e-10
            );
        }
    }
}
