mod cpu;
#[cfg(feature = "cuda")]
mod gpu;
mod solver;
mod structure;
mod transient;
use anyhow::{ensure, Result};
use clap::{parser::ValueSource, CommandFactory, FromArgMatches, Parser, ValueEnum};
use mechanics::{Case, Grid, V};
use solver::{solve, Controls};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

#[derive(Clone, Copy, ValueEnum)]
enum Problem {
    Twist,
    Compression,
    Patch,
    Manufactured,
    Vibration,
}
#[derive(Clone, Copy, ValueEnum)]
enum Analysis {
    Static,
    Transient,
    Structure,
}
#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Cpu,
    Cuda,
}
#[derive(Parser)]
#[command(version, about = "Finite-strain solids and structural frame analysis")]
struct Args {
    #[arg(long, value_enum, default_value = "cpu")]
    backend: Mode,
    #[arg(long, value_enum, default_value = "static")]
    analysis: Analysis,
    /// Versioned structural model in SI units.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Structural analysis cases.
    #[arg(long)]
    suite: Option<PathBuf>,
    /// New directory for the structural manifest and case results.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Persist structural histories every N complete record intervals.
    #[arg(long)]
    checkpoint_every: Option<usize>,
    /// Read structural checkpoints from a prior run and write to a fresh --out.
    #[arg(long)]
    resume_from: Option<PathBuf>,
    /// Defaults to twist for static solves and vibration for transients.
    #[arg(long, value_enum)]
    case: Option<Problem>,
    #[command(flatten)]
    transient: transient::Options,
    /// Subdivisions along each side of the unit cube.
    #[arg(long, default_value_t = 12)]
    n: u32,
    /// Twist angle in radians, shortening fraction, shear amplitude, or initial vibration amplitude.
    #[arg(long, allow_negative_numbers = true)]
    load: Option<f64>,
    /// Static load increments (default 2) or exact number of transient steps.
    #[arg(long)]
    steps: Option<usize>,
    #[arg(long)]
    threads: Option<usize>,
    /// Keep the library's workspace policy for structural CUDA runs.
    #[arg(long)]
    cuda_library_defaults: bool,
    /// Cap structural CUDA workers by estimated solver MiB above the device context.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    cuda_memory_mib: Option<u32>,
    #[arg(long, default_value_t = 1.)]
    mu: f64,
    #[arg(long, default_value_t = 4.)]
    bulk: f64,
    #[arg(long, default_value_t = 1e-8)]
    tol: f64,
    #[arg(long, default_value_t = 1e-3)]
    cg_tol: f64,
    #[arg(long, default_value_t = 2000)]
    max_cg: usize,
    #[arg(long, default_value_t = 25)]
    max_newton: usize,
    /// Write nodal displacements in x-fastest mesh order as whitespace-separated triples.
    #[arg(long)]
    field: Option<PathBuf>,
}
fn main() -> Result<()> {
    let matches = Args::command().get_matches();
    let a = Args::from_arg_matches(&matches)?;
    let structural_cuda = matches!((a.analysis, a.backend), (Analysis::Structure, Mode::Cuda));
    ensure!(
        structural_cuda || !a.cuda_library_defaults,
        "--cuda-library-defaults requires --analysis structure --backend cuda"
    );
    ensure!(
        structural_cuda || a.cuda_memory_mib.is_none(),
        "--cuda-memory-mib requires --analysis structure --backend cuda"
    );
    if matches!(a.analysis, Analysis::Structure) {
        for id in matches.ids() {
            if matches.value_source(id.as_str()) == Some(ValueSource::CommandLine) {
                ensure!(
                    matches!(
                        id.as_str(),
                        "analysis"
                            | "backend"
                            | "model"
                            | "suite"
                            | "out"
                            | "threads"
                            | "cuda_library_defaults"
                            | "cuda_memory_mib"
                            | "checkpoint_every"
                            | "resume_from"
                    ),
                    "{} is a solid mechanics option",
                    id
                );
            }
        }
        let (Some(model), Some(suite), Some(out)) = (&a.model, &a.suite, &a.out) else {
            anyhow::bail!("--analysis structure requires --model, --suite and --out");
        };
        let cuda = structural_cuda.then(|| {
            // cuBLAS creates a workspace pool per handle, including the
            // handle internal to cuSOLVER. One stream uses each handle.
            let key = "CUBLAS_WORKSPACE_CONFIG";
            let workspace = if std::env::var_os(key).is_some() {
                "environment"
            } else if a.cuda_library_defaults {
                "library"
            } else {
                // SAFETY: this is single-threaded CLI startup, before any
                // CUDA, Rayon or other worker initialization. Never change
                // the process environment from a library or a suite worker.
                unsafe { std::env::set_var(key, ":4096:1") };
                ":4096:1"
            };
            structure::CudaOptions {
                workspace,
                #[cfg(feature = "cuda")]
                memory_mib: a.cuda_memory_mib,
            }
        });
        return structure::run(
            model,
            suite,
            out,
            a.threads,
            a.checkpoint_every,
            a.resume_from.as_deref(),
            cuda,
        );
    }
    ensure!(
        a.model.is_none()
            && a.suite.is_none()
            && a.out.is_none()
            && a.checkpoint_every.is_none()
            && a.resume_from.is_none(),
        "--model, --suite, --out and recovery options require --analysis structure"
    );
    ensure!(a.n >= 2, "n must be at least 2");
    ensure!(
        a.n.checked_pow(3)
            .and_then(|cells| cells.checked_mul(6))
            .is_some(),
        "element count exceeds the 32-bit kernel indexing range"
    );
    ensure!(
        a.steps != Some(0) && a.max_cg > 0 && a.max_newton > 0,
        "iteration limits and increments must be positive"
    );
    ensure!(
        [a.mu, a.bulk, a.tol, a.cg_tol]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
            && a.cg_tol < 1.,
        "moduli and tolerances must be finite and positive, cg-tol < 1"
    );
    let problem = a.case.unwrap_or(match a.analysis {
        Analysis::Static => Problem::Twist,
        Analysis::Transient => Problem::Vibration,
        Analysis::Structure => unreachable!(),
    });
    let (case, default_load) = match problem {
        Problem::Vibration => (Case::Vibration, 0.001),
        Problem::Twist => (Case::Twist, 0.55),
        Problem::Compression => (Case::Compression, 0.16),
        Problem::Patch => (Case::Patch, 0.25),
        Problem::Manufactured => (Case::Manufactured, 0.2),
    };
    let load = a.load.unwrap_or(default_load);
    ensure!(load.is_finite(), "load must be finite");
    let g = Grid {
        n: a.n,
        case,
        mu: a.mu,
        bulk: a.bulk,
        load,
        sin: load.sin(),
        cos_minus_one: load.cos() - 1.,
    };
    let start = Instant::now();
    let threads = match a.backend {
        Mode::Cpu => {
            let threads = a
                .threads
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
            ensure!(threads > 0, "threads must be positive");
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global()?;
            threads
        }
        Mode::Cuda => 0,
    };
    if matches!(a.analysis, Analysis::Transient) {
        let plan = transient::Plan::new(g, a.steps, &a.transient)?;
        if let (Some(u), Some(v)) = (&a.field, &a.transient.velocity_field) {
            ensure!(u != v, "displacement and velocity output paths must differ");
        }
        let solution = match a.backend {
            Mode::Cpu => {
                let b = transient::Cpu::new(g, &plan);
                transient::solve(b, g, plan, "cpu", threads, start.elapsed().as_secs_f64())?
            }
            Mode::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    let b = gpu::TransientGpu::new(g, &plan)?;
                    transient::solve(b, g, plan, "cuda", 0, start.elapsed().as_secs_f64())?
                }
                #[cfg(not(feature = "cuda"))]
                anyhow::bail!("CUDA backend requires cargo build --release --features cuda")
            }
        };
        write_field(a.field, solution.u)?;
        write_field(a.transient.velocity_field, solution.v)?;
        println!("{}", serde_json::to_string(&solution.report)?);
        return Ok(());
    }
    ensure!(
        !a.transient.is_set() && !matches!(case, Case::Vibration),
        "vibration and transient options require --analysis transient"
    );
    let controls = Controls {
        steps: a.steps.unwrap_or(2),
        max_cg: a.max_cg,
        max_newton: a.max_newton,
        tol: a.tol,
        cg_tol: a.cg_tol,
    };
    let (report, u) = match a.backend {
        Mode::Cpu => {
            let mut b = cpu::Cpu::new(g);
            solve(
                &mut b,
                g,
                &controls,
                "cpu",
                threads,
                start.elapsed().as_secs_f64(),
            )?
        }
        Mode::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let mut b = gpu::Gpu::new(g)?;
                solve(
                    &mut b,
                    g,
                    &controls,
                    "cuda",
                    0,
                    start.elapsed().as_secs_f64(),
                )?
            }
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("CUDA backend requires cargo build --release --features cuda")
        }
    };
    write_field(a.field, u)?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn write_field(path: Option<PathBuf>, u: Vec<V>) -> Result<()> {
    if let Some(path) = path {
        let mut out = BufWriter::new(File::create(path)?);
        for v in u {
            writeln!(out, "{:.16e} {:.16e} {:.16e}", v.0[0], v.0[1], v.0[2])?;
        }
        out.flush()?;
    }
    Ok(())
}
