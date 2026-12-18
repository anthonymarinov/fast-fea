use serde_json::Value;
use std::{
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};
static FILE_ID: AtomicUsize = AtomicUsize::new(0);
pub fn file() -> PathBuf {
    std::env::temp_dir().join(format!(
        "fast-fea-test-{}-{}",
        std::process::id(),
        FILE_ID.fetch_add(1, Ordering::Relaxed)
    ))
}
pub fn call(args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_fast-fea"));
    if !args.contains(&"--threads") {
        cmd.args(["--threads", "2"]);
    }
    cmd.args(args).output().unwrap()
}
pub fn result(args: &[&str]) -> Value {
    let out = call(args);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}
pub fn solve_field(args: &[&str]) -> (Value, Vec<[f64; 3]>) {
    let path = file();
    let mut full = args.to_vec();
    full.extend(["--field", path.to_str().unwrap()]);
    let result = result(&full);
    (result, read_field(path))
}
pub fn read_field(path: PathBuf) -> Vec<[f64; 3]> {
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    text.lines()
        .map(|l| {
            l.split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        })
        .collect()
}
pub fn number(v: &Value, key: &str) -> f64 {
    v[key].as_f64().unwrap()
}
