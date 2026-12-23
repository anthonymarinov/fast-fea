//! Structural model and response-history driver. Independent of the cube CLI.
mod checkpoint;
mod condensed;
#[cfg(feature = "cuda")]
mod cuda;
mod history;
mod linear;
mod modal;
mod model;
mod nonlinear;
use anyhow::{ensure, Context, Result};
use model::{Input, Model, Nodal};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Suite {
    version: u32,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Case {
    Static { id: String, loads: Nodal },
    Modal { id: String, count: usize },
    History { id: String, input: history::Input },
}

impl Case {
    fn id(&self) -> &str {
        match self {
            Self::Static { id, .. } | Self::Modal { id, .. } | Self::History { id, .. } => id,
        }
    }
    fn solve(
        &self,
        model: &Model,
        checkpoint: Option<&checkpoint::Checkpoint>,
        worker: &mut history::Worker,
    ) -> Result<Value> {
        ensure!(
            !model.effects.active() || matches!(self, Self::History { .. }),
            "P-delta and springs currently require a history case"
        );
        match self {
            Self::Static { loads, .. } => model.elastic_static(loads),
            Self::Modal { count, .. } => model.modes(*count),
            Self::History { input, .. } => input.run(model, checkpoint, worker),
        }
    }
}

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&data).with_context(|| format!("invalid {}", path.display()))
}

fn write(path: &Path, data: &impl Serialize) -> Result<()> {
    let scratch = path.with_extension("partial");
    let mut out = BufWriter::new(File::create(&scratch)?);
    serde_json::to_writer(&mut out, data)?;
    out.flush()?;
    drop(out);
    fs::rename(scratch, path)?;
    Ok(())
}

fn write_rejection(out: &Path, index: usize, error: &anyhow::Error, status: &mut Value) {
    if let Some(rejected) = error.downcast_ref::<linear::RejectedCorrection>() {
        let file = format!("case-{index:04}.linear.json");
        match write(&out.join(&file), rejected) {
            Ok(()) => status["linear_rejection"] = json!(file),
            // Keep the structural failure even if the diagnostic cannot be saved.
            Err(e) => status["linear_rejection_error"] = json!(format!("{e:#}")),
        }
    }
}

pub struct CudaOptions {
    pub workspace: &'static str,
    #[cfg(feature = "cuda")]
    pub memory_mib: Option<u32>,
}

pub fn run(
    model_path: &Path,
    suite_path: &Path,
    out: &Path,
    threads: Option<usize>,
    checkpoint_every: Option<usize>,
    resume_from: Option<&Path>,
    cuda_options: Option<CudaOptions>,
) -> Result<()> {
    let start = Instant::now();
    let cuda = cuda_options.is_some();
    let model_bytes =
        fs::read(model_path).with_context(|| format!("read {}", model_path.display()))?;
    let input = serde_json::from_slice::<Input>(&model_bytes)
        .with_context(|| format!("invalid {}", model_path.display()))?;
    #[cfg(not(feature = "cuda"))]
    let mut model = input.compile()?;
    #[cfg(feature = "cuda")]
    let (mut model, warmup) = if cuda && resume_from.is_none() {
        // Retain the primary context while the workers create their own
        // streams. This helper owns no factors or solver workspace. An
        // unavailable warmup leaves normal per-record error handling intact.
        std::thread::scope(|scope| {
            let init = std::thread::Builder::new()
                .name("cuda-startup".into())
                .spawn_scoped(scope, || {
                    let start = Instant::now();
                    cuda::context().ok().map(|ctx| (ctx, start.elapsed()))
                })
                .ok();
            let compiled = input.compile();
            let wait = Instant::now();
            let ctx = match init {
                Some(h) => h
                    .join()
                    .map_err(|_| anyhow::anyhow!("CUDA startup panicked"))?,
                None => None,
            };
            compiled.map(|model| {
                (
                    model,
                    ctx.map(|(ctx, elapsed)| (ctx, elapsed, wait.elapsed())),
                )
            })
        })?
    } else {
        (input.compile()?, None)
    };
    let mut suite = read::<Suite>(suite_path)?;
    ensure!(
        suite.version == 1 && !suite.cases.is_empty(),
        "expected nonempty structural suite version 1"
    );
    if suite.cases.len() > 1 {
        model.gravity_cache = Some(Mutex::default());
    }
    let mut ids = HashSet::new();
    for case in &mut suite.cases {
        if cuda {
            let Case::History { input, .. } = case else {
                anyhow::bail!("static or modal analysis requires --backend cpu")
            };
            input.use_cuda(&model)?;
        }
        let id = case.id();
        ensure!(
            !id.trim().is_empty() && ids.insert(id),
            "empty or duplicate case ID {id}"
        );
    }
    #[cfg(feature = "cuda")]
    if cuda && suite.cases.len() > 1 {
        // Uniform sparse histories will clone the same converged state.
        // They never need to keep a second device operator for gravity.
        let common = matches!(&suite.cases[0], Case::History { input, .. }
            if suite.cases.iter().all(|c| matches!(c, Case::History { input: other, .. }
                if input.same_gravity(other))));
        model
            .system
            .plans
            .get_or_init(|| cuda::Plans::for_suite(common));
    }
    let recovery = checkpoint::Recovery::new(&model_bytes, &suite, checkpoint_every, resume_from)?;
    drop(model_bytes);
    // Default to one stream on the single supported device. Explicit workers
    // own separate mutable buffers, reduced factors and cuSOLVER handles.
    let workers = threads
        .or_else(|| cuda.then_some(1))
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        .min(suite.cases.len());
    ensure!(workers > 0, "threads must be positive");
    #[cfg(feature = "cuda")]
    let admission = cuda_options
        .as_ref()
        .and_then(|o| o.memory_mib)
        .map(|mib| cuda::Admission::plan(&model, &suite, workers, mib))
        .transpose()?;
    #[cfg(feature = "cuda")]
    let workers = admission.as_ref().map_or(workers, |plan| plan.workers);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)
        .with_context(|| format!("expected a fresh output directory at {}", out.display()))?;
    if let Some(r) = &recovery {
        r.publish(out)?;
    }
    let setup = start.elapsed().as_secs_f64();
    let execute = |i: usize, worker: &mut history::Worker| {
        let case = &suite.cases[i];
        let file = format!("case-{i:04}.json");
        let t = Instant::now();
        let checkpoint = recovery.as_ref().and_then(|r| r.case(case.id(), out));
        let result = case
            .solve(&model, checkpoint.as_ref(), worker)
            .and_then(|data| write(&out.join(&file), &data));
        let elapsed = t.elapsed().as_secs_f64();
        match result {
            Ok(()) => json!({"id":case.id(), "status":"ok", "file":file, "elapsed_s":elapsed}),
            Err(err) => {
                let mut status = json!({"id":case.id(), "status":"failed", "error":format!("{err:#}"), "elapsed_s":elapsed});
                write_rejection(out, i, &err, &mut status);
                status
            }
        }
    };
    // Exactly one workspace per admitted worker, even if a nested Rayon
    // join helps other tasks. Start one case on each, then take the next
    // queued motion as soon as a worker is free. Preserve input order.
    let next = AtomicUsize::new(workers);
    let completed = pool.broadcast(|thread| {
        let mut worker = history::Worker::default();
        let mut results = vec![];
        let mut i = thread.index();
        while i < suite.cases.len() {
            results.push((i, execute(i, &mut worker)));
            i = next.fetch_add(1, Ordering::Relaxed);
        }
        results
    });
    let mut cases = vec![Value::Null; suite.cases.len()];
    for (i, status) in completed.into_iter().flatten() {
        cases[i] = status;
    }
    let failed = cases.iter().filter(|c| c["status"] != "ok").count();
    let manifest = out.join("manifest.json");
    let (backend, solver) = if cuda {
        ("cuda", "hybrid-cusolver-lu")
    } else if suite.cases.iter().any(|c| {
        matches!(c, Case::History {input,..}
        if input.linear_solver == Some(history::LinearSolver::ElasticCondensed))
    }) {
        ("cpu", "faer-cholesky-lu")
    } else {
        ("cpu", "faer-lu")
    };
    let mut report = json!({"version":1,"backend":backend,"solver":solver,"workers":workers,
        "joints":model.nodes.len(),"members":model.members.len(),"equations":model.system.graph.ncols(),
        "entries":model.system.k.len(),"setup_s":setup,"elapsed_s":start.elapsed().as_secs_f64(),
        "cases":cases,"failed":failed});
    #[cfg(feature = "cuda")]
    if let Some((_, elapsed, wait)) = &warmup {
        report["cuda_context_s"] = json!(elapsed.as_secs_f64());
        report["cuda_context_wait_s"] = json!(wait.as_secs_f64());
    }
    if let Some(options) = cuda_options {
        report["cuda_workspace"] = json!(options.workspace);
    }
    #[cfg(feature = "cuda")]
    if let Some(plan) = admission {
        report["cuda_memory"] = json!(plan);
    }
    write(&manifest, &report)?;
    println!(
        "{}",
        json!({"manifest":manifest,"cases":cases.len(),"failed":failed,"elapsed_s":start.elapsed().as_secs_f64()})
    );
    ensure!(
        failed == 0,
        "{failed} structural cases failed, see {}",
        manifest.display()
    );
    Ok(())
}
