fn main() {
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    for path in [
        "kernels/src",
        "kernels/Cargo.toml",
        "kernels/Cargo.lock",
        "crates/mechanics",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=FEA_NIGHTLY");
    let target = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("device");
    let toolchain = std::env::var("FEA_NIGHTLY").unwrap_or_else(|_| "nightly".into());
    let status = std::process::Command::new("rustup")
        .args([
            "run",
            &toolchain,
            "cargo",
            "build",
            "--manifest-path",
            "kernels/Cargo.toml",
            "--release",
            "--locked",
            "--target",
            "nvptx64-nvidia-cuda",
            "--target-dir",
        ])
        .arg(&target)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("RUSTC_WRAPPER")
        .status()
        .expect("launch Rust PTX build");
    assert!(
        status.success(),
        "Rust PTX build failed; see README for toolchain setup"
    );
    println!(
        "cargo:rustc-env=FEA_PTX={}",
        target
            .join("nvptx64-nvidia-cuda/release/fea_kernels.ptx")
            .display()
    );
}
