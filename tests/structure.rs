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
    fn run(&self, extra: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_fast-fea"))
            .current_dir(&self.0)
            .args([
                "--analysis",
                "structure",
                "--model",
                "model.json",
                "--suite",
                "suite.json",
                "--out",
                "out",
            ])
            .args(extra)
            .output()
            .unwrap()
    }
    fn read(&self, file: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join("out").join(file)).unwrap()).unwrap()
    }
    fn ok(&self) -> Value {
        let out = self.run(&[]);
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
        for triple in v.as_array_mut().unwrap().chunks_exact_mut(3) {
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
