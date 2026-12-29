use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Run(PathBuf);

impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Run {
    fn new(model: &Value, suite: &Value) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "struct-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("model.json"), model.to_string()).unwrap();
        fs::write(dir.join("suite.json"), suite.to_string()).unwrap();
        Self(dir)
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_fast-fea"));
        cmd.current_dir(&self.0).args([
            "--analysis",
            "structure",
            "--model",
            "model.json",
            "--suite",
            "suite.json",
            "--out",
            "out",
        ]);
        cmd
    }
    fn run(&self, extra: &[&str]) -> Output {
        self.command().args(extra).output().unwrap()
    }
    fn read(&self, file: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join("out").join(file)).unwrap()).unwrap()
    }
    fn ok(&self) -> Value {
        self.ok_with(&[])
    }
    fn ok_with(&self, args: &[&str]) -> Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "{} {:?}",
            String::from_utf8_lossy(&out.stderr),
            fs::read_to_string(self.0.join("out/manifest.json"))
        );
        self.read("case-0000.json")
    }
    fn error(&self, extra: &[&str], why: &str) {
        let out = self.run(extra);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && err.contains(why) && !err.contains("panicked"),
            "{err}"
        );
    }
}

fn fixture(name: &str) -> (Value, Value) {
    let load = |suffix: &str| {
        serde_json::from_slice(
            &fs::read(format!("benchmarks/seismic/{name}{suffix}.json")).unwrap(),
        )
        .unwrap()
    };
    (load(""), load("-suite"))
}

fn check(v: &Value, x: f64, tol: f64) {
    let y = v.as_f64().unwrap();
    assert!(
        (x - y).abs() < tol,
        "expected {x}, got {y}, tolerance {tol}"
    );
}

#[test]
fn b0_static_and_modal() {
    let (m, s) = fixture("b0");
    let run = Run::new(&m, &s);
    let r = run.ok();
    check(&r["displacements"]["tip"][1], 0.005625, 1e-13);
    check(&r["displacements"]["tip"][5], 0.0028125, 1e-13);
    check(&r["reactions"]["base"][1], -10000., 1e-7);
    check(&r["reactions"]["base"][5], -30000., 1e-7);
    let modal = run.read("case-0001.json");
    let mode = &modal["modes"][0];
    check(&mode["period_s"], 0.5162163488590927, 1e-11);
    check(&mode["effective_mass"][1], 12000., 1e-7);
    assert_eq!(run.read("manifest.json")["equations"], 6);
    run.error(&[], "fresh output");
}

#[test]
fn eccentric_end_offset_and_release() {
    let (mut m, s) = fixture("b0");
    m["members"][0]["offsets"] = json!([[0, 0, 0], [1, 0, 0]]);
    let r = Run::new(&m, &s).ok();
    check(&r["reactions"]["base"][5], -30000., 1e-7);
    check(&r["local_actions"]["beam"][11], -10000., 1e-7);
    let (mut m, s) = fixture("b1");
    m["members"][2]["releases"] = json!([["rz"], []]);
    let r = Run::new(&m, &s).ok();
    check(&r["local_actions"]["cd"][5], 0., 1e-9);
    assert!(r["local_actions"]["cd"][11].as_f64().unwrap().abs() > 1000.);
}

#[test]
fn truss_with_nested_ties() {
    let (mut m, mut s) = fixture("b0");
    m["members"][0]["section"] = json!({"kind":"truss","e":2e11,"area":0.02});
    m["nodes"][1]["fixed"] = json!(["y", "z", "rx", "ry", "rz"]);
    for id in ["u", "v"] {
        m["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id":id,"xyz":[3,0,0],"fixed":["y","z","rx","ry","rz"]}));
    }
    m["constraints"] = json!([{"kind":"equal","slave":"v","master":"u","dofs":["x"]},
                            {"kind":"equal","slave":"u","master":"tip","dofs":["x"]}]);
    s["cases"].as_array_mut().unwrap().truncate(1);
    s["cases"][0]["loads"] = json!({"v":[1000,0,0,0,0,0]});
    let r = Run::new(&m, &s).ok();
    for id in ["tip", "u", "v"] {
        check(&r["displacements"][id][0], 7.5e-7, 1e-15);
    }
    check(&r["reactions"]["base"][0], -1000., 1e-9);
}

#[test]
fn invalid_data_and_mechanisms_are_diagnosed() {
    let (m, s) = fixture("b0");
    let invalid = |path: &str, value: Value, why: &str| {
        let mut input = m.clone();
        *input.pointer_mut(path).unwrap() = value;
        Run::new(&input, &s).error(&[], why);
    };
    invalid("/nodes/0/fixed", json!([]), "base");
    invalid("/members/0/nodes/1", json!("nope"), "unknown joint nope");
    invalid("/members/0/section/e", json!(-1), "member beam");
    invalid("/members/0/section/y", json!([1, 0, 0]), "parallel");
    invalid("/nodes/1/id", json!("base"), "duplicate joint");
    invalid("/units", json!("US"), "SI");
    let mut other = m.clone();
    other["constraints"] = json!([{"kind":"equal","master":"tip","slave":"tip","dofs":["x"]}]);
    Run::new(&other, &s).error(&[], "cyclic constraint at tip.x");
    Run::new(&m, &s).error(&["--load", "0"], "solid mechanics option");
    Run::new(&m, &s).error(&["--backend", "cuda"], "requires --backend cpu");
}

#[test]
fn failed_case_does_not_hide_successful_cases() {
    let (m, mut s) = fixture("b0");
    s["cases"][1]["count"] = json!(2);
    let run = Run::new(&m, &s);
    run.error(&["--threads", "2"], "1 structural cases failed");
    let manifest = run.read("manifest.json");
    assert_eq!(manifest["failed"], 1);
    assert_eq!(manifest["cases"][0]["status"], "ok");
    assert_eq!(manifest["cases"][1]["status"], "failed");
    assert!(!run.0.join("out/case-0001.json").exists());
}

fn reference(name: &str) -> Value {
    let path = format!("tests/reference/seismic/{name}.json");
    let data: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert_eq!(data["opensees"], "3.8.0");
    data["cases"].clone()
}

fn compare_vectors(actual: &Value, expected: &Value, tol: f64) {
    let a = actual.as_array().unwrap();
    let b = expected.as_array().unwrap();
    assert_eq!(a.len(), b.len());
    for (value, target) in a.iter().zip(b) {
        check(value, target.as_f64().unwrap(), tol);
    }
}

#[test]
fn elastic_frames_match_opensees() {
    for name in ["b0", "b1", "s1"] {
        let (m, s) = fixture(name);
        let run = Run::new(&m, &s);
        run.ok();
        let expected = reference(name);
        for (i, case) in s["cases"].as_array().unwrap().iter().enumerate() {
            let result = run.read(&format!("case-{i:04}.json"));
            let target = &expected[case["id"].as_str().unwrap()];
            if case["kind"] == "modal" {
                let modes = target["modes"].as_array().unwrap();
                assert_eq!(result["modes"].as_array().unwrap().len(), modes.len());
                for (j, mode) in modes.iter().enumerate() {
                    let got = &result["modes"][j];
                    check(&got["period_s"], mode["period_s"].as_f64().unwrap(), 1e-10);
                    compare_vectors(&got["effective_mass"], &mode["effective_mass"], 1e-6);
                }
                if name == "s1" {
                    for d in 0..2 {
                        let sum: f64 = result["modes"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v["effective_mass"][d].as_f64().unwrap())
                            .sum();
                        assert!((sum - 405000.).abs() < 1e-6);
                    }
                }
            } else {
                for (key, entries) in target.as_object().unwrap() {
                    let tol = if key == "displacements" { 1e-11 } else { 1e-6 };
                    for (id, vector) in entries.as_object().unwrap() {
                        compare_vectors(&result[key][id], vector, tol);
                    }
                }
            }
        }
    }
}

#[test]
fn portal_response_rotates_and_local_actions_are_invariant() {
    let (mut m, mut s) = fixture("b1");
    let mut expected = Run::new(&m, &s).ok();
    let rotate = |v: &mut Value| {
        for triple in v.as_array_mut().unwrap().as_chunks_mut::<3>().0 {
            let (x, y) = (triple[0].as_f64().unwrap(), triple[1].as_f64().unwrap());
            triple[0] = json!(0.6 * x - 0.8 * y);
            triple[1] = json!(0.8 * x + 0.6 * y);
        }
    };
    for node in m["nodes"].as_array_mut().unwrap() {
        rotate(&mut node["xyz"]);
    }
    for member in m["members"].as_array_mut().unwrap() {
        rotate(&mut member["section"]["y"]);
    }
    for force in s["cases"][0]["loads"].as_object_mut().unwrap().values_mut() {
        rotate(force);
    }
    let result = Run::new(&m, &s).ok();
    for key in ["reactions", "displacements", "local_actions"] {
        for (id, v) in expected[key].as_object_mut().unwrap() {
            if key != "local_actions" {
                rotate(v);
            }
            compare_vectors(
                &result[key][id],
                v,
                if key == "displacements" { 1e-11 } else { 1e-6 },
            );
        }
    }
    m["nodes"][0]["fixed"] = json!([]);
    m["nodes"][1]["fixed"] = json!([]);
    Run::new(&m, &s).error(&[], "mechanism");
}

fn history(input: Value) -> Value {
    json!({"version":1,"cases":[{"id":"motion","kind":"history","input":input}]})
}

#[test]
fn oscillator_second_order_free_decay_and_work_balance() {
    // Sinusoidal ground acceleration for one cycle, followed by free vibration.
    let (m, _) = fixture("b0");
    let w = (3.0_f64 * 2e11 * 8e-5 / (27. * 12000.)).sqrt();
    let omega = std::f64::consts::TAU;
    let exact = |t: f64| (omega / w * (w * t).sin() - (omega * t).sin()) / (w * w - omega * omega);
    let mut previous = None;
    for n in [50, 100, 200] {
        let h = 1. / n as f64;
        let record: Vec<_> = (0..=2 * n)
            .map(|i| {
                [
                    0.,
                    if i < n {
                        (omega * i as f64 * h).sin()
                    } else {
                        0.
                    },
                ]
            })
            .collect();
        let suite = history(json!({"dt_s":h,"ground_xy_m_s2":record,"watch":["tip","base"]}));
        let r = Run::new(&m, &suite).ok();
        let hist = &r["history"];
        assert_eq!(r["dynamic_factorizations"], 1);
        let mut max_error: f64 = 0.;
        let mut peak_energy: f64 = 0.;
        for i in 0..=2 * n {
            let t = i as f64 * h;
            let u = hist["joints"]["tip"]["u"][i][1].as_f64().unwrap();
            check(&hist["time_s"][i], t, 1e-14);
            check(
                &hist["joints"]["tip"]["absolute_xy_m_s2"][i][1],
                -w * w * u,
                1e-10,
            );
            let e = &hist["energy"][i];
            let strain = 0.5 * 12000. * w * w * u * u;
            check(&e["internal_work_j"], strain, 1e-8);
            check(&e["balance_j"], 0., 1e-8);
            if i <= n {
                max_error = max_error.max((u - exact(t)).abs());
            }
            if i == n {
                peak_energy = e["input_j"].as_f64().unwrap();
                assert!(peak_energy > 0.);
            }
            if i >= n {
                check(&e["kinetic_j"], peak_energy - strain, 1e-8);
            }
        }
        if let Some(coarse) = previous {
            assert!(
                (3.8..4.2).contains(&(coarse / max_error)),
                "{coarse} to {max_error}"
            );
        }
        previous = Some(max_error);
    }
}

#[test]
fn unchanged_gravity_and_paired_samples() {
    let (m, _) = fixture("b0");
    let mut input = json!({"dt_s":0.01,"ground_xy_m_s2":[[0,0],[0,0],[0,0]],
        "gravity":{"tip":[0,10000,0,0,0,0]},"watch":["tip","base"],
        "subdivisions":4,"rayleigh":[0.25,0.001],"scale_xy":[-2,3]});
    let r = Run::new(&m, &history(input.clone())).ok();
    assert_eq!(r["steps"], 8);
    for i in 0..3 {
        check(&r["history"]["joints"]["tip"]["u"][i][1], 0.005625, 1e-13);
        check(&r["history"]["energy"][i]["kinetic_j"], 0., 1e-18);
    }
    input["ground_xy_m_s2"][1] = json!([0.5, 1]);
    let r = Run::new(&m, &history(input.clone())).ok();
    assert_eq!(
        r["history"]["joints"]["base"]["absolute_xy_m_s2"][1],
        json!([-1., 3.])
    );
    assert!(r["history"]["joints"]["tip"]["u"][1][1].as_f64().unwrap() < 0.005625);
    assert!(r["history"]["energy"][2]["damping_j"].as_f64().unwrap() > 0.);
    input["ground_xy_m_s2"][0] = json!([0, 1]);
    let run = Run::new(&m, &history(input));
    run.error(&[], "1 structural cases failed");
    assert!(run.read("manifest.json")["cases"][0]["error"]
        .as_str()
        .unwrap()
        .contains("starting at zero"));
}

fn check_record(result: &Value, target: &Value, input: &Value) {
    let steps = input["ground_xy_m_s2"].as_array().unwrap().len();
    let times = result["time_s"].as_array().unwrap();
    assert_eq!(times.len(), steps);
    assert_eq!(result["energy"].as_array().unwrap().len(), steps);
    for key in ["joints", "story_shears", "springs"] {
        let channels = |value: &Value| value[key].as_object().map_or(0, |map| map.len());
        assert_eq!(channels(result), channels(target), "mismatched {key}");
    }
    for value in [result, target] {
        assert_eq!(
            value["joints"].as_object().unwrap().len(),
            input["watch"].as_array().unwrap().len()
        );
        assert_eq!(
            value["drifts"].as_array().unwrap().len(),
            input["drifts"].as_array().unwrap().len()
        );
    }
    for (i, t) in times.iter().enumerate() {
        check(t, i as f64 * input["dt_s"].as_f64().unwrap(), 1e-12);
        check(&result["energy"][i]["balance_j"], 0., 1e-5);
    }
    let compare = |a: &Value, b: &Value, tol: f64| {
        assert_eq!(a.as_array().unwrap().len(), steps);
        assert_eq!(b.as_array().unwrap().len(), steps);
        for i in 0..steps {
            compare_vectors(&a[i], &b[i], tol);
        }
    };
    for (id, series) in target["joints"].as_object().unwrap() {
        for (key, tol) in [("u", 1e-10), ("absolute_xy_m_s2", 1e-8)] {
            compare(&result["joints"][id][key], &series[key], tol);
        }
    }
    if let Some(stories) = target["story_shears"].as_object() {
        for (id, shear) in stories {
            compare(&result["story_shears"][id]["xy_n"], shear, 1e-4);
        }
    }
    for (i, drifts) in target["drifts"].as_array().unwrap().iter().enumerate() {
        let got = &result["drifts"][i];
        assert_eq!(got["nodes"], input["drifts"][i]);
        compare(&got["xy"], drifts, 1e-10);
        for d in 0..2 {
            let (pos, val) = (0..steps)
                .map(|j| (j, drifts[j][d].as_f64().unwrap()))
                .max_by(|(_, x), (_, y)| x.abs().total_cmp(&y.abs()))
                .unwrap();
            check(&got["peak"][d]["value"], val, 1e-10);
            if val != 0. {
                assert_eq!(got["peak"][d]["time_s"], times[pos]);
            }
        }
    }
}

#[test]
fn paired_response_matches_opensees_at_every_sample() {
    for name in ["d1", "s1-motion"] {
        let (m, _) = fixture(name.trim_end_matches("-motion"));
        let suite: Value = serde_json::from_slice(
            &fs::read(format!("benchmarks/seismic/{name}-suite.json")).unwrap(),
        )
        .unwrap();
        let result = Run::new(&m, &suite).ok();
        check_record(
            &result["history"],
            &reference(name)["pulse"],
            &suite["cases"][0]["input"],
        );
    }
}

#[test]
fn p_delta_and_reversing_hinges_match_opensees() {
    let (model, suite) = fixture("s1-nonlinear");
    let result = Run::new(&model, &suite).ok();
    let target = &reference("s1-nonlinear")["pulse"];
    let record = &result["history"];
    check_record(record, target, &suite["cases"][0]["input"]);
    assert_eq!(result["cutbacks"], json!([]));
    assert_eq!(record["springs"].as_object().unwrap().len(), 12);
    assert!(check_hinges(&model, record, target) >= 8);
}

#[test]
fn constant_axial_strength_matches_independent_opensees_frame() {
    let reference = archived_history("axial-frame");
    let mut model = reference["model"].clone();
    let mut suite = json!({"version":1, "cases":[reference["case"]]});
    let (backend, solver, _) = frame_solver();
    let input = &mut suite["cases"][0]["input"];
    input["linear_solver"] = json!(solver);
    input["equilibrium_rtol"] = json!(1e-12);
    let result = Run::new(&model, &suite).ok_with(&["--backend", backend]);
    assert_eq!(result["cutbacks"], json!([]));
    let record = &result["history"];
    let target = &reference["response"];
    check_record(record, target, &suite["cases"][0]["input"]);
    // Recover first yield and work using the independently integrated strengths.
    for h in model["springs"].as_array_mut().unwrap() {
        h["yield_moment"] = reference["capacities"][h["id"].as_str().unwrap()].clone();
    }
    assert!(check_hinges(&model, record, target) >= 8);
}

#[test]
fn axial_interaction_rejects_ambiguous_or_infeasible_strengths() {
    let reference = archived_history("axial-frame");
    let model = &reference["model"];
    let suite = json!({"version":1, "cases":[reference["case"]]});
    for p in [-1., 1_600_000.] {
        let mut invalid = model.clone();
        invalid["springs"][0]["axial_interaction"]["compression_n"] = json!(p);
        Run::new(&invalid, &suite).error(&[], "invalid axial_interaction");
    }
    let mut invalid = model.clone();
    invalid["springs"][0]["yield_moment"] = json!(100_000.);
    Run::new(&invalid, &suite).error(&[], "specify exactly one");
    invalid["springs"][0]
        .as_object_mut()
        .unwrap()
        .remove("yield_moment");
    invalid["springs"][0]
        .as_object_mut()
        .unwrap()
        .remove("axial_interaction");
    Run::new(&invalid, &suite).error(&[], "specify exactly one");
}

fn check_hinges(model: &Value, record: &Value, target: &Value) -> usize {
    let n = model["springs"].as_array().unwrap().len();
    assert_eq!(record["springs"].as_object().unwrap().len(), n);
    assert_eq!(target["springs"].as_object().unwrap().len(), n);
    let mut reversals = 0;
    for spring in model["springs"].as_array().unwrap() {
        let id = spring["id"].as_str().unwrap();
        let k = spring["k"].as_f64().unwrap();
        let my = spring["yield_moment"].as_f64().unwrap();
        let b = spring["b"].as_f64().unwrap();
        let got = &record["springs"][id];
        let mut first = None;
        let mut dissipated = 0.;
        let mut previous = 0.;
        let mut signs = [false; 2];
        assert_eq!(
            target["springs"][id].as_array().unwrap().len(),
            record["time_s"].as_array().unwrap().len()
        );
        // Infer plastic work from the independent Steel01 deformation and stress.
        for key in ["rotation_rad", "moment_nm", "dissipated_j"] {
            assert_eq!(
                got[key].as_array().unwrap().len(),
                record["time_s"].as_array().unwrap().len()
            );
        }
        for (i, sample) in target["springs"][id].as_array().unwrap().iter().enumerate() {
            let angle = sample[0].as_f64().unwrap();
            let moment = sample[1].as_f64().unwrap();
            check(&got["rotation_rad"][i], angle, 1e-10);
            check(&got["moment_nm"][i], moment, 1e-4);
            let plastic = (angle - moment / k) / (1. - b);
            let dp = plastic - previous;
            if dp.abs() > 1e-12 {
                signs[usize::from(dp > 0.)] = true;
                first.get_or_insert(i);
            }
            dissipated += (1. - b) * my * dp.abs();
            check(&got["dissipated_j"][i], dissipated, 1e-5);
            previous = plastic;
        }
        assert_eq!(
            got["first_yield_s"],
            first.map_or(Value::Null, |i| record["time_s"][i].clone()),
            "first yield at {id}"
        );
        if signs == [true, true] {
            reversals += 1;
        }
    }
    reversals
}

fn archived_history(name: &str) -> Value {
    use flate2::read::GzDecoder;
    let file = fs::File::open(format!("tests/reference/seismic/{name}.json.gz")).unwrap();
    let reference: Value = serde_json::from_reader(GzDecoder::new(file)).unwrap();
    assert_eq!(reference["opensees"], "3.8.0");
    reference
}

fn frame_solver() -> (&'static str, &'static str, &'static str) {
    if cfg!(feature = "cuda") {
        ("cuda", "sparse", "cuda_sparse")
    } else {
        ("cpu", "condensed", "condensed")
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "large numerical regression, run in release mode"
)]
fn large_frame_matches_opensees_beyond_the_dense_cuda_limit() {
    let reference = archived_history("frame-48-8");
    let model = &reference["model"];
    let mut suite = json!({"version":1, "cases":[reference["cases"][0]]});
    let (backend, solver, reported) = frame_solver();
    let input = &mut suite["cases"][0]["input"];
    input["newton"] = json!("modified");
    input["linear_solver"] = json!(solver);
    input["equilibrium_rtol"] = json!(1e-12);
    let run = Run::new(model, &suite);
    let result = run.ok_with(&["--backend", backend]);
    let manifest = run.read("manifest.json");
    assert_eq!(manifest["equations"], 12000);
    assert_eq!(manifest["members"], 10800);
    if backend == "cuda" {
        let setup = manifest["setup_s"].as_f64().unwrap();
        for key in ["cuda_context_s", "cuda_context_wait_s"] {
            assert!((0.0..=setup).contains(&manifest[key].as_f64().unwrap()));
        }
    } else {
        assert!(manifest.get("cuda_context_s").is_none());
    }
    assert_eq!(manifest["backend"], backend);
    assert_eq!(result["linear_solver"], reported);
    assert_eq!(result["gravity_reused"], false);
    if backend == "cuda" {
        assert_eq!(result["gpu"]["influence_solves"], 2);
        assert_eq!(result["gpu"]["cache_bytes_added"], 0);
    }
    check_large(&reference, &suite["cases"][0], &result, (72, 44));
}

fn check_large(reference: &Value, case: &Value, result: &Value, events: (usize, usize)) {
    let model = &reference["model"];
    let target = &reference["responses"][case["id"].as_str().unwrap()];
    assert_eq!(result["steps"], 90);
    assert_eq!(result["cutbacks"], json!([]));
    let accepted = result["accepted"].as_array().unwrap();
    assert_eq!(accepted.len(), 90);
    for (i, step) in accepted.iter().enumerate() {
        assert_eq!(step["dt_s"], 0.02);
        assert_eq!(step["time_s"], (i + 1) as f64 * 0.02);
        assert!(step["residual_inf"].as_f64().unwrap().is_finite());
    }
    if result["linear_solver"] == "cuda_sparse" {
        let gpu = &result["gpu"];
        assert!(gpu.get("full_retry").is_none());
        assert!(gpu["block_groups"].as_u64().unwrap() > 1);
        assert_eq!(gpu["update_rows"], 432);
        assert_eq!(gpu["factorizations"], gpu["reduced_factorizations"]);
    }
    let h = &result["history"];
    assert_eq!(h["story_shears"].as_object().unwrap().len(), 48);
    assert_eq!(h["drifts"].as_array().unwrap().len(), 49);
    check_record(h, target, &case["input"]);
    let reversals = check_hinges(model, h, target);
    let hinges = h["springs"].as_object().unwrap();
    assert_eq!(hinges.len(), 192);
    let yielded = hinges
        .values()
        .filter(|s| !s["first_yield_s"].is_null())
        .count();
    assert_eq!((yielded, reversals), events);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "large numerical regression, run in release mode"
)]
fn concurrent_wide_frame_motions_match_independent_opensees_histories() {
    let reference = archived_history("frame-48-8");
    let (backend, solver, reported) = frame_solver();
    let mut suite = json!({"version":1, "cases":reference["cases"]});
    let cases = suite["cases"].as_array_mut().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let input = &mut case["input"];
        input["newton"] = json!("modified");
        input["linear_solver"] = json!(solver);
        input["equilibrium_rtol"] = json!(1e-12);
        input["profile"] = json!(true);
    }
    let run = Run::new(&reference["model"], &suite);
    run.ok_with(&["--backend", backend, "--threads", "4"]);
    let manifest = run.read("manifest.json");
    assert_eq!(manifest["workers"], 4);
    let mut totals = [0u64; 5];
    for (i, events) in [(72, 44), (62, 28), (66, 0), (68, 24)]
        .into_iter()
        .enumerate()
    {
        let status = &manifest["cases"][i];
        let case = &suite["cases"][i];
        assert_eq!(status["id"], case["id"]);
        let r = run.read(status["file"].as_str().unwrap());
        assert_eq!(r["linear_solver"], reported);
        check_large(&reference, case, &r, events);
        let reused = u64::from(r["gravity_reused"].as_bool().unwrap());
        totals[0] += reused;
        if backend == "cpu" {
            continue;
        }
        let gpu = &r["gpu"];
        assert_eq!(gpu["sparse_anchors"], 2 - reused);
        check_dynamic_graph(&r);
        for (j, key) in [
            "sparse_anchors",
            "plan_cache_hits",
            "influence_solves",
            "influence_cache_hits",
        ]
        .into_iter()
        .enumerate()
        {
            totals[j + 1] += gpu[key].as_u64().unwrap();
        }
    }
    assert_eq!(totals[0], 3);
    if backend == "cuda" {
        assert_eq!(totals[1..], [5, 3, 2, 3]);
    }
}

// Both archived frames use a fixed time step and have no rejected steps.
// Every dynamic correction replays the graph. Only the first tangent
// needs a new elastic anchor instead of an early submission.
fn check_dynamic_graph(r: &Value) {
    let gpu = &r["gpu"];
    assert!(gpu.get("full_retry").is_none());
    let corrections: u64 = r["accepted"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| step["corrections"].as_u64().unwrap())
        .sum();
    assert_eq!(gpu["graph_builds"], 1);
    assert_eq!(gpu["graph_launches"], corrections);
    assert_eq!(
        gpu["early_solves"],
        r["dynamic_factorizations"].as_u64().unwrap() - 1
    );
    assert_eq!(
        gpu["triangular_solves"],
        2 * gpu["solves"].as_u64().unwrap()
    );
    assert!(r["profile"]["early_launch_s"].as_f64().unwrap() > 0.);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "large numerical regression, run in release mode"
)]
fn twelve_story_ridgecrest_history_matches_opensees() {
    let reference = archived_history("frame-12-6-ridgecrest");
    let (backend, solver, reported) = frame_solver();
    let mut suite = json!({"version":1, "cases":[reference["case"]]});
    let input = &mut suite["cases"][0]["input"];
    input["newton"] = json!("modified");
    input["linear_solver"] = json!(solver);
    input["equilibrium_rtol"] = json!(1e-12);
    input["profile"] = json!(true);
    let run = Run::new(&reference["model"], &suite);
    let r = run.ok_with(&["--backend", backend]);
    assert_eq!(run.read("manifest.json")["equations"], 1848);
    assert_eq!(r["linear_solver"], reported);
    assert_eq!(r["steps"], 2201);
    let steps = r["accepted"].as_array().unwrap();
    assert_eq!(steps.len(), 2201);
    let evaluations: u64 = steps
        .iter()
        .map(|s| s["corrections"].as_u64().unwrap() + 1)
        .sum();
    let profile = &r["profile"];
    assert_eq!(profile["residual_evaluations"], evaluations);
    let compensated = profile["compensated_evaluations"].as_u64().unwrap();
    assert!(compensated > 0 && compensated < evaluations);
    let forces = profile["force_s"].as_f64().unwrap();
    let accurate = profile["compensated_force_s"].as_f64().unwrap();
    let effects = profile["nonlinear_s"].as_f64().unwrap();
    assert!(accurate > 0. && accurate < forces);
    assert!(effects > 0. && effects + forces <= profile["residual_s"].as_f64().unwrap());
    assert_eq!(r["cutbacks"], json!([]));
    if backend == "cuda" {
        check_dynamic_graph(&r);
    }
    let h = &r["history"];
    let target = &reference["response"];
    check_record(h, target, &suite["cases"][0]["input"]);
    let reversals = check_hinges(&reference["model"], h, target);
    let yielded = h["springs"]
        .as_object()
        .unwrap()
        .values()
        .filter(|spring| !spring["first_yield_s"].is_null())
        .count();
    assert_eq!((yielded, reversals), (44, 42));
}

fn check_ridgecrest(backend: &str, method: &str) {
    let (model, mut suite) = fixture("ridgecrest");
    let reference = archived_history("ridgecrest");
    assert_eq!(reference["model"], model);
    assert_eq!(reference["case"], suite["cases"][0]);
    suite["cases"][0]["input"]["linear_solver"] = json!(method);
    let input = &suite["cases"][0]["input"];
    let output = Run::new(&model, &suite).ok_with(&["--backend", backend]);
    let record = &output["history"];
    let target = &reference["response"];
    assert_eq!(output["steps"], 2201);
    assert_eq!(output["cutbacks"], json!([]));
    assert_eq!(output["accepted"].as_array().unwrap().len(), 2201);
    check_record(record, target, input);
    assert!(check_hinges(&model, record, target) >= 8);
    let yielded = record["springs"]
        .as_object()
        .unwrap()
        .values()
        .filter(|s| !s["first_yield_s"].is_null())
        .count();
    assert_eq!(yielded, 16);
    // Use the final 100 intervals of zero excitation, including both
    // endpoints. Check the full drift range as well as the signed mean.
    for (i, series) in target["drifts"].as_array().unwrap().iter().enumerate() {
        let residual = &record["drifts"][i]["residual"];
        assert_eq!(residual["window_s"], input["residual_window_s"]);
        for d in 0..2 {
            let tail: Vec<_> = series.as_array().unwrap()[2101..]
                .iter()
                .map(|v| v[d].as_f64().unwrap())
                .collect();
            let integral: f64 = tail.windows(2).map(|p| (p[0] + p[1]) * 0.5).sum();
            check(&residual["mean_xy"][d], integral / 100., 1e-10);
            check(
                &residual["max_xy"][d],
                tail.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                1e-10,
            );
            check(
                &residual["min_xy"][d],
                tail.iter().copied().fold(f64::INFINITY, f64::min),
                1e-10,
            );
        }
    }
    if backend == "cuda" {
        let gpu = &output["gpu"];
        assert_eq!(output["linear_solver"], "cuda_sparse");
        assert!(gpu.get("full_retry").is_none());
        assert!(
            gpu["reduced_rows_min"].as_u64().unwrap() < gpu["reduced_rows_max"].as_u64().unwrap()
        );
        assert!(gpu["reduced_rows_max"].as_u64().unwrap() < gpu["update_rows"].as_u64().unwrap());
    } else {
        assert_eq!(output["linear_solver"], method);
    }
}

#[test]
fn recorded_ridgecrest_motion_matches_independent_opensees_history() {
    check_ridgecrest("cpu", "condensed");
    check_ridgecrest("cpu", "elastic_condensed");
}

#[test]
fn substeps_preserve_peaks_and_yield_events_between_saved_samples() {
    let (model, mut suite) = fixture("ridgecrest");
    let events: Value = serde_json::from_slice(
        &fs::read("tests/reference/seismic/ridgecrest-events.json").unwrap(),
    )
    .unwrap();
    assert_eq!(events["opensees"], "3.8.0");
    let input = &mut suite["cases"][0]["input"];
    input["subdivisions"] = json!(2);
    input["linear_solver"] = json!("condensed");
    let dt = input["dt_s"].as_f64().unwrap() / 2.;
    assert_eq!(events["dt_s"], dt);
    let output = Run::new(&model, &suite).ok();
    let h = &output["history"];
    let steps = events["samples"].as_u64().unwrap() - 1;
    assert_eq!(output["steps"], steps);
    assert_eq!(output["cutbacks"], json!([]));
    assert_eq!(h["time_s"].as_array().unwrap().len() as u64 * 2, steps + 2);
    let peaks = events["drift_peaks"].as_array().unwrap();
    assert_eq!(peaks.len(), h["drifts"].as_array().unwrap().len());
    let mut off_grid_peaks = 0;
    for (i, axes) in peaks.iter().enumerate() {
        for d in 0..2 {
            let peak = &h["drifts"][i]["peak"][d];
            let index = axes[d]["index"].as_u64().unwrap();
            check(&peak["time_s"], index as f64 * dt, 1e-12);
            check(&peak["value"], axes[d]["value"].as_f64().unwrap(), 1e-10);
            off_grid_peaks += index % 2;
        }
    }
    let mut off_grid_yields = 0;
    let hinges = events["springs"].as_object().unwrap();
    assert_eq!(hinges.len(), h["springs"].as_object().unwrap().len());
    for (id, target) in hinges {
        let hinge = &h["springs"][id];
        if let Some(i) = target["first_yield_index"].as_u64() {
            check(&hinge["first_yield_s"], i as f64 * dt, 1e-12);
            off_grid_yields += i % 2;
        } else {
            assert!(hinge["first_yield_s"].is_null());
        }
        check(
            hinge["dissipated_j"].as_array().unwrap().last().unwrap(),
            target["dissipated_j"].as_f64().unwrap(),
            1e-5,
        );
    }
    assert!(off_grid_peaks > 0 && off_grid_yields > 0);
}

#[cfg(feature = "cuda")]
#[test]
fn recorded_ridgecrest_motion_matches_opensees_on_sparse_cuda() {
    check_ridgecrest("cuda", "sparse");
}

#[test]
fn floor_grillage_matches_opensees_through_plastic_reversals() {
    let reference = archived_history("tower-three");
    let model = &reference["model"];
    let mut case = reference["case"].clone();
    let (backend, solver) = if cfg!(feature = "cuda") {
        ("cuda", "sparse")
    } else {
        ("cpu", "elastic_condensed")
    };
    case["input"]["linear_solver"] = json!(solver);
    let run = Run::new(model, &json!({"version":1, "cases":[case]}));
    let r = run.ok_with(&["--backend", backend]);
    assert_eq!(run.read("manifest.json")["equations"], 1398);
    assert_eq!(r["newton"], "initial_stress");
    assert_eq!(r["steps"], 90);
    assert_eq!(r["cutbacks"], json!([]));
    assert!(r["profile"]["refined_evaluations"].as_u64().unwrap() > 0);
    assert!(r["gpu"].get("full_retry").is_none());
    let target = &reference["response"];
    check_record(&r["history"], target, &case["input"]);
    assert_eq!(check_hinges(model, &r["history"], target), 48);
}

#[test]
fn initial_stress_matches_signed_recorded_histories_and_reuses_factors() {
    let (backend, solver, reported) = frame_solver();
    let (model, mut suite) = fixture("ridgecrest");
    let input = &mut suite["cases"][0]["input"];
    input["linear_solver"] = json!(solver);
    input["newton"] = json!("initial_stress");
    input["profile"] = json!(true);
    input["equilibrium_rtol"] = json!(1e-12);
    let r = Run::new(&model, &suite).ok_with(&["--backend", backend]);
    let target = &archived_history("ridgecrest")["response"];
    assert_eq!(r["newton"], "initial_stress");
    assert_eq!(r["linear_solver"], reported);
    assert_eq!(r["steps"], 2201);
    assert_eq!(r["cutbacks"], json!([]));
    assert_eq!(r["profile"]["initial_stress_fallbacks"], 0);
    assert!(r["dynamic_factorizations"].as_u64().unwrap() < 2201);
    assert!(r["gpu"].get("full_retry").is_none());
    check_record(&r["history"], target, &suite["cases"][0]["input"]);
    assert!(check_hinges(&model, &r["history"], target) >= 8);
}

#[test]
fn initial_stress_switches_to_full_tangent_on_slow_convergence() {
    let (backend, _, _) = frame_solver();
    let (model, mut suite) = fixture("s1-nonlinear");
    let input = &mut suite["cases"][0]["input"];
    input["linear_solver"] = json!("sparse");
    input["dt_s"] = json!(0.04);
    input["profile"] = json!(true);
    input["equilibrium_rtol"] = json!(1e-12);
    input["newton"] = json!("initial_stress");
    let r = Run::new(&model, &suite).ok_with(&["--backend", backend]);
    assert!(r["profile"]["initial_stress_fallbacks"].as_u64().unwrap() > 0);
    assert!(r["gpu"].get("full_retry").is_none());
    assert_eq!(r["cutbacks"], json!([]));
    suite["cases"][0]["input"]["newton"] = json!("full");
    let full = Run::new(&model, &suite).ok_with(&["--backend", backend]);
    for (id, hinge) in full["history"]["springs"].as_object().unwrap() {
        for key in ["moment_nm", "rotation_rad"] {
            for (i, v) in hinge[key].as_array().unwrap().iter().enumerate() {
                check(
                    &r["history"]["springs"][id][key][i],
                    v.as_f64().unwrap(),
                    if key == "moment_nm" { 1e-4 } else { 1e-10 },
                );
            }
        }
    }
}

#[test]
fn initial_stress_restores_gravity_and_rejects_failed_steps() {
    let (backend, solver, _) = frame_solver();
    let (model, mut suite) = fixture("s1-nonlinear");
    let input = &mut suite["cases"][0]["input"];
    input["linear_solver"] = json!(solver);
    input["newton"] = json!("initial_stress");
    input["max_iterations"] = json!(1);
    input["max_cutbacks"] = json!(1);
    let failed = Run::new(&model, &suite);
    failed.error(
        &["--backend", backend, "--checkpoint-every", "1"],
        "1 structural cases failed",
    );
    let dir = failed.0.join("out");
    assert!(!dir.join("case-0000.json").exists());
    suite["cases"][0]["input"]["max_iterations"] = json!(20);
    let r = Run::new(&model, &suite).ok_with(&[
        "--backend",
        backend,
        "--resume-from",
        dir.to_str().unwrap(),
    ]);
    assert_eq!(
        r["steps"].as_u64().unwrap(),
        r["accepted"].as_array().unwrap().len() as u64
    );
    assert_eq!(r["history"]["time_s"].as_array().unwrap().len(), 91);
    assert!(!r["cutbacks"].as_array().unwrap().is_empty());
    assert!(r["gpu"].get("full_retry").is_none());
    let repeat = Run::new(&model, &suite).ok_with(&[
        "--backend",
        backend,
        "--resume-from",
        dir.to_str().unwrap(),
    ]);
    for key in ["accepted", "history", "cutbacks"] {
        assert!(r[key] == repeat[key], "{key} did not replay");
    }
}

#[test]
fn modified_newton_refreshes_on_reversal_and_matches_reference() {
    let (model, mut suite) = fixture("s1-nonlinear");
    suite["cases"][0]["input"]["newton"] = json!("modified");
    suite["cases"][0]["input"]["profile"] = json!(true);
    let r = Run::new(&model, &suite).ok();
    let target = &reference("s1-nonlinear")["pulse"];
    check_record(&r["history"], target, &suite["cases"][0]["input"]);
    let steps = r["accepted"].as_array().unwrap();
    let corrections: u64 = steps
        .iter()
        .map(|s| s["corrections"].as_u64().unwrap())
        .sum();
    let factors = r["dynamic_factorizations"].as_u64().unwrap();
    assert!(factors > steps.len() as u64 && factors < corrections);
    assert_eq!(r["newton"], "modified");
    assert!(r["profile"]["factor_s"].as_f64().unwrap() > 0.);
    assert_eq!(r["cutbacks"], json!([]));
    for (id, loop_data) in target["springs"].as_object().unwrap() {
        for (i, pair) in loop_data.as_array().unwrap().iter().enumerate() {
            check(
                &r["history"]["springs"][id]["moment_nm"][i],
                pair[1].as_f64().unwrap(),
                1e-4,
            );
        }
    }
}

#[test]
fn cuda_memory_controls_require_the_structural_cuda_backend() {
    let (model, suite) = fixture("d1");
    for args in [
        &["--cuda-library-defaults"][..],
        &["--cuda-memory-mib", "256"],
    ] {
        let run = Run::new(&model, &suite);
        run.error(args, "requires --analysis structure --backend cuda");
        assert!(!run.0.join("out").exists());
    }
}

#[cfg(feature = "cuda")]
#[test]
fn impossible_cuda_budget_fails_before_publishing_a_run() {
    let (model, suite) = fixture("s1-nonlinear");
    let run = Run::new(&model, &suite);
    run.error(
        &["--backend", "cuda", "--cuda-memory-mib", "1"],
        "cannot admit one worker",
    );
    assert!(!run.0.join("out").exists());
}

#[cfg(feature = "cuda")]
#[test]
fn budgeted_cuda_queues_records_in_order_and_isolates_failures() {
    let (model, mut suite) = fixture("d1");
    let mut pulse = suite["cases"][0].clone();
    pulse["input"]["linear_solver"] = json!("sparse");
    let cases: Vec<_> = (0..40)
        .map(|i| {
            let mut case = pulse.clone();
            case["id"] = json!(format!("pulse-{i}"));
            if i == 34 {
                case["input"]["watch"] = json!(["nonexistent"]);
            }
            case
        })
        .collect();
    suite["cases"] = json!(cases);
    let run = Run::new(&model, &suite);
    let output = run
        .command()
        .env_remove("CUBLAS_WORKSPACE_CONFIG")
        .args([
            "--backend",
            "cuda",
            "--threads",
            "40",
            "--cuda-memory-mib",
            "512",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("1 structural cases failed"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest = run.read("manifest.json");
    let memory = &manifest["cuda_memory"];
    assert_eq!(memory["requested_workers"], 40);
    let workers = manifest["workers"].as_u64().unwrap();
    assert_eq!(memory["workers"], workers);
    assert!((1..40).contains(&workers));
    let bytes = |key: &str| memory[key].as_u64().unwrap();
    assert_eq!(bytes("budget_bytes"), 512 << 20);
    assert_eq!(
        bytes("estimated_bytes"),
        bytes("shared_bytes") + workers * bytes("per_worker_bytes")
    );
    assert!(bytes("estimated_bytes") <= bytes("usable_bytes"));
    assert!(bytes("estimated_bytes") + bytes("per_worker_bytes") > bytes("usable_bytes"));
    let first = run.read("case-0000.json");
    check_record(
        &first["history"],
        &reference("d1")["pulse"],
        &pulse["input"],
    );
    for i in 0..40 {
        let case = &manifest["cases"][i];
        assert_eq!(case["id"], format!("pulse-{i}"));
        if i == 34 {
            assert_eq!(case["status"], "failed");
            assert!(case["error"].as_str().unwrap().contains("nonexistent"));
        } else {
            assert_eq!(case["status"], "ok");
            let result = run.read(case["file"].as_str().unwrap());
            assert_eq!(result["history"], first["history"]);
            assert_eq!(result["accepted"], first["accepted"]);
        }
    }
}

#[test]
fn concurrent_suite_preserves_order_and_isolates_failed_records() {
    let (model, mut suite) = fixture("d1");
    let single = Run::new(&model, &suite).ok();
    let mut cases = vec![];
    for i in 0..11 {
        let mut case = suite["cases"][0].clone();
        case["id"] = json!(format!("record-{i}"));
        if i == 4 {
            case["input"]["watch"] = json!(["nonexistent"]);
        }
        cases.push(case);
    }
    suite["cases"] = json!(cases);
    let run = Run::new(&model, &suite);
    run.error(&["--threads", "4"], "1 structural cases failed");
    let manifest = run.read("manifest.json");
    assert_eq!(manifest["workers"], 4);
    for i in 0..11 {
        let c = &manifest["cases"][i];
        assert_eq!(c["id"], format!("record-{i}"));
        if i == 4 {
            assert_eq!(c["status"], "failed");
            assert!(c["error"].as_str().unwrap().contains("nonexistent"));
        } else {
            assert_eq!(c["status"], "ok");
            assert_eq!(single, run.read(c["file"].as_str().unwrap()));
        }
    }
}

#[test]
fn dense_and_condensed_cpu_solvers_match_reference_with_both_newton_strategies() {
    for method in ["dense", "condensed", "elastic_condensed"] {
        let (model, mut suite) = fixture("s1-nonlinear");
        let mut first = suite["cases"][0].clone();
        first["input"]["linear_solver"] = json!(method);
        let mut second = first.clone();
        second["id"] = json!("modified");
        second["input"]["newton"] = json!("modified");
        suite["cases"] = json!([first, second]);
        let run = Run::new(&model, &suite);
        let results = [run.ok(), run.read("case-0001.json")];
        let target = &reference("s1-nonlinear")["pulse"];
        for result in results {
            assert_eq!(result["linear_solver"], method);
            assert_eq!(result["cutbacks"], json!([]));
            check_record(&result["history"], target, &suite["cases"][0]["input"]);
            for (id, pairs) in target["springs"].as_object().unwrap() {
                for (i, pair) in pairs.as_array().unwrap().iter().enumerate() {
                    let joint = &result["history"]["springs"][id];
                    check(&joint["moment_nm"][i], pair[1].as_f64().unwrap(), 1e-4);
                    check(&joint["rotation_rad"][i], pair[0].as_f64().unwrap(), 1e-10);
                }
            }
        }
    }
}

#[test]
fn symmetric_floors_translate_without_torsion() {
    let (mut model, _) = fixture("s1");
    for node in model["nodes"].as_array_mut().unwrap() {
        if node.get("mass").is_some() {
            node["mass"] = json!([15000, 15000, 0, 0, 0, 0]);
        }
    }
    let suite = history(json!({"dt_s":0.02,"ground_xy_m_s2":[[0,0],[1,-2],[0,0]],
                            "watch":["311","322"]}));
    let h = &Run::new(&model, &suite).ok()["history"];
    for i in 1..3 {
        let center = &h["joints"]["311"]["u"][i];
        let corner = &h["joints"]["322"]["u"][i];
        check(&center[5], 0., 1e-12);
        for d in 0..2 {
            let v = center[d].as_f64().unwrap();
            assert!(v.abs() > 1e-6);
            check(&corner[d], v, 1e-12);
        }
    }
}

#[test]
fn invalid_nonlinear_inputs_and_exhausted_newton_are_visible() {
    let (mut model, mut suite) = fixture("s1-nonlinear");
    suite["cases"][0]["input"]["max_iterations"] = json!(1);
    let run = Run::new(&model, &suite);
    run.error(&[], "1 structural cases failed");
    let m = run.read("manifest.json");
    let why = m["cases"][0]["error"].as_str().unwrap();
    assert!(
        why.contains("last accepted time") && why.contains("Newton limit 1"),
        "{why}"
    );
    assert!(!run.0.join("out/case-0000.json").exists());
    model["springs"][0]["b"] = json!(1);
    Run::new(&model, &suite).error(&[], "invalid bilinear law");
    model["springs"][0]["b"] = json!(0.02);
    model["springs"][0]["nodes"][0] = json!("000");
    Run::new(&model, &suite).error(&[], "distinct coincident joints");
}

#[test]
fn resume_off_grid_failure_during_hinge_reversal_matches_uninterrupted_run() {
    check_off_grid_restart("cpu", None);
    check_off_grid_restart("cpu", Some("elastic_condensed"));
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_rebuilds_condensed_factors_on_off_grid_restart() {
    check_off_grid_restart("cuda", None);
    check_off_grid_restart("cuda", Some("sparse"));
}

fn check_off_grid_restart(backend: &str, solver: Option<&str>) {
    let (model, mut suite) = fixture("s1-nonlinear");
    let input = &mut suite["cases"][0]["input"];
    if let Some(method) = solver {
        input["linear_solver"] = json!(method);
    }
    input["ground_xy_m_s2"].as_array_mut().unwrap().truncate(48);
    input["max_iterations"] = json!(2);
    input["max_cutbacks"] = json!(3);
    let failed = Run::new(&model, &suite);
    failed.error(
        &["--backend", backend, "--checkpoint-every", "20"],
        "1 structural cases failed",
    );
    let m = failed.read("manifest.json");
    assert!(
        m["cases"][0]["error"]
            .as_str()
            .unwrap()
            .contains("last accepted time 0.91 s"),
        "{m}"
    );
    let dir = failed.0.join("out");
    let saved = fs::read(dir.join("case-0000.checkpoint")).unwrap();
    assert!(!dir.join("case-0000.json").exists());

    suite["cases"][0]["input"]["max_cutbacks"] = json!(4);
    let resumed = Run::new(&model, &suite);
    let output = resumed.run(&["--backend", backend, "--resume-from", dir.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{} {:?}",
        String::from_utf8_lossy(&output.stderr),
        fs::read_to_string(resumed.0.join("out/manifest.json"))
    );
    assert!(resumed
        .read("manifest.json")
        .get("cuda_context_s")
        .is_none());
    let after = resumed.read("case-0000.json");
    let whole = Run::new(&model, &suite).ok_with(&["--backend", backend]);
    if backend == "cuda" {
        assert_eq!(
            after["linear_solver"],
            if solver == Some("sparse") {
                "cuda_sparse"
            } else {
                "cuda_condensed"
            }
        );
        assert_eq!(after["gpu"]["workspace_reused"], false);
        assert!(after["gpu"]["influence_solves"].as_u64().unwrap() > 1);
        assert!(after["gpu"].get("full_retry").is_none());
    }
    let n = after["restored_steps"].as_u64().unwrap() as usize;
    check(&after["accepted"][n - 1]["time_s"], 0.91, 1e-14);
    assert_eq!(after["history"]["time_s"].as_array().unwrap().len(), 48);
    for key in ["history", "accepted", "cutbacks", "steps"] {
        assert!(after[key] == whole[key], "{key} changed across restart");
    }
    let hinge = &after["history"]["springs"]["h-101-111"];
    assert!(hinge["dissipated_j"][44].as_f64().unwrap() > 0.);
    assert!(
        hinge["moment_nm"][44].as_f64().unwrap() > 0.
            && hinge["moment_nm"][45].as_f64().unwrap() < 0.
    );
    assert_eq!(fs::read(dir.join("case-0000.checkpoint")).unwrap(), saved);
}

#[test]
fn restart_by_case_id_rejects_corruption_and_changes_to_physics() {
    let (model, mut suite) = fixture("d1");
    let mut alternate = suite["cases"][0].clone();
    alternate["id"] = json!("smaller");
    alternate["input"]["scale_xy"] = json!([0.4, 1.]);
    suite["cases"].as_array_mut().unwrap().push(alternate);
    let source = Run::new(&model, &suite);
    assert!(source.run(&["--checkpoint-every", "45"]).status.success());
    let dir = source.0.join("out");
    let args = ["--resume-from", dir.to_str().unwrap()];
    suite["cases"].as_array_mut().unwrap().reverse();
    let resumed = Run::new(&model, &suite);
    assert!(resumed.run(&args).status.success());
    let case = resumed.read("case-0000.json");
    assert_eq!(case["restored_steps"], 90);
    assert!(case["history"] == source.read("case-0001.json")["history"]);
    let mut different = model.clone();
    different["nodes"][1]["mass"][0] = json!(15000.);
    Run::new(&different, &suite).error(&args, "model mismatch");
    let mut changed = suite.clone();
    changed["cases"][0]["input"]["ground_xy_m_s2"][5][0] = json!(1.);
    Run::new(&model, &changed).error(&args, "record mismatch");
    let path = dir.join("case-0001.checkpoint");
    let mut bytes = fs::read(&path).unwrap();
    bytes[33] ^= 1;
    fs::write(&path, bytes).unwrap();
    let bad = Run::new(&model, &suite);
    bad.error(&args, "1 structural cases failed");
    let m = bad.read("manifest.json");
    assert!(m["cases"][0]["error"]
        .as_str()
        .unwrap()
        .contains("checksum"));
    assert_eq!(m["cases"][1]["status"], "ok");
    Run::new(&model, &suite).error(&["--checkpoint-every", "0"], "must be positive");
}

#[test]
fn residual_window_uses_quiet_samples_and_reports_remaining_oscillation() {
    let (model, mut suite) = fixture("s1-nonlinear");
    suite["cases"][0]["input"]["residual_window_s"] = json!([1.4, 1.8]);
    let result = Run::new(&model, &suite).ok();
    let expected = reference("s1-nonlinear");
    for (i, r) in result["history"]["drifts"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let residual = &r["residual"];
        compare_vectors(&residual["window_s"], &json!([1.4, 1.8]), 1e-12);
        for d in 0..2 {
            let xs: Vec<_> = (70..=90)
                .map(|j| expected["pulse"]["drifts"][i][j][d].as_f64().unwrap())
                .collect();
            let avg = (xs.iter().sum::<f64>() - 0.5 * (xs[0] + xs[20])) / 20.;
            check(&residual["mean_xy"][d], avg, 1e-10);
            check(
                &residual["min_xy"][d],
                xs.iter().copied().fold(f64::INFINITY, f64::min),
                1e-10,
            );
            check(
                &residual["max_xy"][d],
                xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                1e-10,
            );
        }
    }
    for invalid in [[0., 1.8], [1.4, 1.4], [1.41, 1.8], [1.4, 2.]] {
        suite["cases"][0]["input"]["residual_window_s"] = json!(invalid);
        let bad = Run::new(&model, &suite);
        bad.error(&[], "1 structural cases failed");
        assert!(bad.read("manifest.json")["cases"][0]["error"]
            .as_str()
            .unwrap()
            .contains("residual"));
    }
}

#[cfg(feature = "cuda")]
#[test]
fn hybrid_cuda_runs_independent_streams_and_matches_opensees() {
    let (model, mut suite) = fixture("s1-nonlinear");
    let mut modified = suite["cases"][0].clone();
    modified["id"] = json!("modified");
    modified["input"]["newton"] = json!("modified");
    suite["cases"].as_array_mut().unwrap().push(modified);
    suite["cases"][0]["input"]["linear_solver"] = json!("dense");
    let run = Run::new(&model, &suite);
    let out = run.run(&["--backend", "cuda", "--threads", "2"]);
    assert!(
        out.status.success(),
        "{} {:?}",
        String::from_utf8_lossy(&out.stderr),
        fs::read_to_string(run.0.join("out/manifest.json"))
    );
    let manifest = run.read("manifest.json");
    assert_eq!(manifest["backend"], "cuda");
    assert_eq!(manifest["solver"], "hybrid-cusolver-lu");
    assert_eq!(manifest["workers"], 2);
    let target = &reference("s1-nonlinear")["pulse"];
    for i in 0..2 {
        let result = run.read(&format!("case-{i:04}.json"));
        assert_eq!(result["linear_solver"], ["cuda_dense", "cuda_condensed"][i]);
        let gpu = &result["gpu"];
        let calls = gpu["factorizations"].as_u64().unwrap();
        let solves = gpu["solves"].as_u64().unwrap();
        assert!(calls >= 90 && solves >= calls);
        let reduced = gpu["reduced_solves"].as_u64().unwrap();
        let influence = gpu["influence_solves"].as_u64().unwrap();
        assert_eq!(gpu["reduced_triangular_pairs"], reduced);
        assert_eq!(gpu["status_reads"], calls + influence);
        assert_eq!(gpu["triangular_solves"], 2 * solves);
        assert_eq!(
            gpu["permutation_builds"],
            calls - gpu["reduced_factorizations"].as_u64().unwrap()
        );
        assert_eq!(gpu["status_batches"], calls + influence);
        assert!(gpu.get("full_retry").is_none());
        if i == 1 {
            assert_eq!(gpu["update_rows"], 27);
            assert_eq!(influence, 2);
            assert_eq!(gpu["reduced_factorizations"], calls - 2);
            assert!(reduced > 90);
        } else {
            assert_eq!(reduced + influence, 0);
        }
        assert!(gpu["host_to_device_bytes"].as_u64().unwrap() > 0);
        assert!(gpu["device_to_host_bytes"].as_u64().unwrap() > 0);
        assert_eq!(result["cutbacks"], json!([]));
        let h = &result["history"];
        check_record(h, target, &suite["cases"][i]["input"]);
        for (id, series) in target["springs"].as_object().unwrap() {
            for (j, pair) in series.as_array().unwrap().iter().enumerate() {
                let hinge = &h["springs"][id];
                check(&hinge["rotation_rad"][j], pair[0].as_f64().unwrap(), 1e-10);
                check(&hinge["moment_nm"][j], pair[1].as_f64().unwrap(), 1e-4);
            }
        }
    }
}

fn verify_gravity_isolation(backend: &str, solver: &str) {
    let (model, mut suite) = fixture("s1-nonlinear");
    let mut pulse = suite["cases"][0].clone();
    pulse["input"]["linear_solver"] = json!(solver);
    let mut cases = vec![pulse; 8];
    for (i, case) in cases.iter_mut().enumerate() {
        case["id"] = json!(format!("motion-{i}"));
    }
    cases[1]["input"]["scale_xy"] = json!([-0.7, 0.6]);
    cases[2]["input"]["rayleigh"] = json!([0.12, 0.002]);
    cases[3]["input"]["gravity"] = json!({});
    cases[4]["input"]["equilibrium_rtol"] = json!(1e-12);
    cases[5]["input"]["subdivisions"] = json!(2);
    cases[6]["input"]["max_iterations"] = json!(1);
    suite["cases"] = json!(cases);
    // A serial queue fixes the cache owner. The last record starts after
    // a failed Newton iteration has discarded the previous workspace.
    let run = Run::new(&model, &suite);
    run.error(
        &["--backend", backend, "--threads", "1"],
        "1 structural cases failed",
    );
    assert_eq!(run.read("manifest.json")["cases"][6]["status"], "failed");
    let first = run.read("case-0000.json");
    for (i, case) in cases.iter().enumerate() {
        if i == 6 {
            continue;
        }
        let got = run.read(&format!("case-{i:04}.json"));
        assert_eq!(got["gravity_reused"], matches!(i, 1 | 5 | 7));
        let single =
            Run::new(&model, &json!({"version":1,"cases":[case]})).ok_with(&["--backend", backend]);
        assert_eq!(single["gravity_reused"], false);
        for key in ["history", "accepted", "cutbacks", "dynamic_factorizations"] {
            assert_eq!(got[key], single[key], "{backend} case {i} {key}");
        }
        if i == 1 {
            assert_ne!(first["history"], got["history"]);
        }
        if i == 7 {
            assert_eq!(first["history"], got["history"]);
            if backend == "cuda" {
                assert_eq!(got["gpu"]["workspace_reused"], false);
                assert_eq!(got["gpu"]["influence_solves"], 0);
                assert_eq!(got["gpu"]["influence_cache_hits"], 1);
                assert_eq!(got["gpu"]["block_upload_bytes"], 0);
            }
        }
    }
}

#[test]
fn condensed_gravity_matches_independent_records_after_changes_and_failure() {
    verify_gravity_isolation("cpu", "condensed");
    verify_gravity_isolation("cpu", "elastic_condensed");
}

#[cfg(feature = "cuda")]
#[test]
fn sparse_gravity_matches_independent_records_after_changes_and_failure() {
    verify_gravity_isolation("cuda", "sparse");
}

#[cfg(feature = "cuda")]
#[test]
fn structural_workspace_policy_is_local_to_the_cli_and_respects_overrides() {
    let (model, mut suite) = fixture("s1-nonlinear");
    let input = &mut suite["cases"][0]["input"];
    input["linear_solver"] = json!("sparse");
    let target = reference("s1-nonlinear");
    for (external, library, expected) in [
        (false, false, ":4096:1"),
        (false, true, "library"),
        (true, false, "environment"),
        (true, true, "environment"),
    ] {
        let run = Run::new(&model, &suite);
        let mut cmd = run.command();
        cmd.args(["--backend", "cuda"])
            .env_remove("CUBLAS_WORKSPACE_CONFIG");
        if library {
            cmd.arg("--cuda-library-defaults");
        }
        if external {
            cmd.env("CUBLAS_WORKSPACE_CONFIG", ":4096:8");
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(run.read("manifest.json")["cuda_workspace"], expected);
        check_record(
            &run.read("case-0000.json")["history"],
            &target["pulse"],
            &suite["cases"][0]["input"],
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn sparse_cuda_matches_elastic_and_nonlinear_records_and_shares_only_matching_plans() {
    for name in ["d1", "s1-nonlinear"] {
        let (model, mut suite) = fixture(name);
        let mut pulse = suite["cases"][0].clone();
        pulse["input"]["linear_solver"] = json!("sparse");
        pulse["input"]["profile"] = json!(true);
        let mut copy = pulse.clone();
        copy["id"] = json!("copy");
        suite["cases"] = json!([pulse, copy]);
        let run = Run::new(&model, &suite);
        let a = run.ok_with(&["--backend", "cuda", "--threads", "2"]);
        let b = run.read("case-0001.json");
        assert_eq!(a["history"], b["history"]);
        check_record(&a["history"], &reference(name)["pulse"], &pulse["input"]);
        let mut hits = 0;
        for r in [&a, &b] {
            assert_eq!(r["linear_solver"], "cuda_sparse");
            let check = r["profile"]["linear_check_s"].as_f64().unwrap();
            assert!(check > 0. && check < r["profile"]["solve_check_s"].as_f64().unwrap());
            let gpu = &r["gpu"];
            assert_eq!(gpu["permutation_builds"], 0);
            assert!(gpu.get("full_retry").is_none());
            assert!(gpu["block_entries"].as_u64().unwrap() > 0);
            // No couplings exist for a single band. Only the two local
            // triangular operators run, including on the elastic path.
            assert_eq!(gpu["block_groups"], 1);
            assert_eq!(gpu["block_stages"], 2);
            assert_eq!(gpu["graph_builds"], 0);
            assert_eq!(gpu["graph_launches"], 0);
            assert_eq!(gpu["early_solves"], 0);
            assert_eq!(gpu["factorizations"], gpu["reduced_factorizations"]);
            assert_eq!(
                gpu["reduced_solves"].as_u64().unwrap() > 0,
                name == "s1-nonlinear"
            );
            hits += gpu["plan_cache_hits"].as_u64().unwrap();
        }
        assert_ne!(a["gravity_reused"], b["gravity_reused"]);
        let total = |key: &str| {
            [&a, &b]
                .iter()
                .map(|r| r["gpu"][key].as_u64().unwrap())
                .sum::<u64>()
        };
        assert_eq!(hits, 1);
        if name == "s1-nonlinear" {
            assert_eq!(total("sparse_anchors"), 3);
            assert_eq!(total("influence_solves"), 2);
            assert_eq!(total("influence_cache_hits"), 1);
            // Only the dynamic matrix and its 27 columns stay cached.
            let dynamic = [&a, &b]
                .into_iter()
                .find(|r| r["gravity_reused"] == true)
                .unwrap();
            let bytes = total("cache_bytes_added");
            assert!(bytes > 8 * 102 * 27);
            assert!(bytes < total("block_upload_bytes") + 8 * 102 * 27);
            assert_eq!(dynamic["gpu"]["sparse_anchors"], 1);
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cpu_build_never_substitutes_cpu_for_a_cuda_request() {
    let (model, suite) = fixture("s1-nonlinear");
    Run::new(&model, &suite).error(&["--backend", "cuda"], "--features cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_worker_reuses_only_allocations_and_discards_failed_workspaces() {
    let (model, mut suite) = fixture("s1-nonlinear");
    let pulse = suite["cases"][0].clone();
    let mut different = pulse.clone();
    different["id"] = json!("changed-damping");
    different["input"]["rayleigh"] = json!([0.12, 0.002]);
    different["input"]["gravity"] = json!({});
    let mut duplicate = pulse.clone();
    duplicate["id"] = json!("again");
    let mut bad = pulse.clone();
    bad["id"] = json!("failure");
    bad["input"]["max_iterations"] = json!(1);
    let mut last = pulse.clone();
    last["id"] = json!("after-failure");
    suite["cases"] = json!([pulse, different, duplicate, bad, last]);
    let run = Run::new(&model, &suite);
    run.error(
        &["--backend", "cuda", "--threads", "1"],
        "1 structural cases failed",
    );
    let manifest = run.read("manifest.json");
    assert_eq!(manifest["cases"][3]["status"], "failed");
    let a = run.read("case-0000.json");
    let b = run.read("case-0001.json");
    let c = run.read("case-0002.json");
    let d = run.read("case-0004.json");
    assert_eq!(a["gpu"]["workspace_reused"], false);
    assert_eq!(b["gpu"]["workspace_reused"], true);
    assert_eq!(c["gpu"]["workspace_reused"], true);
    assert_eq!(d["gpu"]["workspace_reused"], false);
    assert_ne!(a["history"], b["history"]);
    assert_eq!(a["history"], c["history"]);
    assert_eq!(a["history"], d["history"]);
    assert_eq!(a["gpu"]["solves"], c["gpu"]["solves"]);
    assert!(a["gpu"]["host_to_device_bytes"].as_u64() > c["gpu"]["host_to_device_bytes"].as_u64());
}

#[cfg(feature = "cuda")]
#[test]
fn elastic_condensation_requires_the_cpu_backend() {
    let (model, mut suite) = fixture("s1-nonlinear");
    suite["cases"][0]["input"]["linear_solver"] = json!("elastic_condensed");
    Run::new(&model, &suite).error(&["--backend", "cuda"], "elastic_condensed is CPU only");
}

#[test]
fn cyclic_hinges_validate_parameters_and_resume_with_damage() {
    let (mut model, mut suite) = fixture("s1-nonlinear");
    for invalid in [
        json!({"onset_rad":0.2,"capacity_rad":0.1,"residual_fraction":0.5}),
        json!({"capacity_rad":0.1,"residual_fraction":0.}),
        json!({"capacity_rad":0.,"residual_fraction":0.5}),
    ] {
        model["springs"][0]["deterioration"] = invalid;
        Run::new(&model, &suite).error(&[], "invalid deterioration");
    }
    model["springs"][0]["deterioration"] = json!({"capacity_rad":0.27,"residual_fraction":0.28});
    let data = &mut suite["cases"][0]["input"];
    data["ground_xy_m_s2"].as_array_mut().unwrap().truncate(48);
    data["max_iterations"] = json!(3);
    data["max_cutbacks"] = json!(0);
    let start = Run::new(&model, &suite);
    start.error(&["--checkpoint-every", "20"], "1 structural cases failed");
    suite["cases"][0]["input"]["max_cutbacks"] = json!(1);
    let whole = Run::new(&model, &suite).ok();
    let dir = start.0.join("out");
    let resumed = Run::new(&model, &suite).ok_with(&["--resume-from", dir.to_str().unwrap()]);
    let n = resumed["restored_steps"].as_u64().unwrap() as usize;
    assert!(n > 0 && n < whole["accepted"].as_array().unwrap().len());
    let history = &whole["history"]["springs"];
    let z = history["h-101-111"]["cumulative_plastic_rad"]
        .as_array()
        .unwrap();
    assert!(z[44].as_f64().unwrap() > 0.);
    assert!(z.windows(2).all(|a| a[0].as_f64() <= a[1].as_f64()));
    assert!(history["h-110-111"].get("cumulative_plastic_rad").is_none());
    for key in ["history", "accepted", "cutbacks", "steps"] {
        assert!(whole[key] == resumed[key], "{key} changed across restart");
    }
}
