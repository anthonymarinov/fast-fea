use crate::solver::Backend;
use crate::transient::{Dynamics, Plan};
use anyhow::{Context, Result};
use cudarc::{driver::*, nvrtc::Ptx};
use mechanics::dynamics::{Element, Node, Step, Totals};
use mechanics::{Block, Grid, Material, V};
use std::{collections::HashMap, sync::Arc};

// The host and device compile the same repr(C) POD definitions. Only the
// following concrete types can be passed through this driver ABI wrapper.
#[repr(transparent)]
#[derive(Clone, Copy)]
struct Dev<T>(T);
macro_rules! device_type {
    ($t:ty) => {
        unsafe impl DeviceRepr for Dev<$t> {}
        unsafe impl ValidAsZeroBits for Dev<$t> {}
    };
}
device_type!(Grid);
device_type!(V);
device_type!(Block);
device_type!(Material);
device_type!(Element);
device_type!(Node);
device_type!(Step);
device_type!(Totals);

type Functions = HashMap<&'static str, CudaFunction>;

pub struct Gpu {
    g: Dev<Grid>,
    s: Arc<CudaStream>,
    funcs: Functions,
    u: CudaSlice<Dev<V>>,
    base: CudaSlice<Dev<V>>,
    force: CudaSlice<Dev<V>>,
    states: CudaSlice<Dev<Material>>,
    rows: CudaSlice<f64>,
    diag: CudaSlice<Dev<Block>>,
    r: CudaSlice<Dev<V>>,
    p: CudaSlice<Dev<V>>,
    z: CudaSlice<Dev<V>>,
    dx: CudaSlice<Dev<V>>,
    ap: CudaSlice<Dev<V>>,
    metric: CudaSlice<f64>,
    partial: CudaSlice<f64>,
}
fn launch_config(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(128) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}
// Each call below mirrors its Rust PTX entry point, including the output
// mutability. All allocations and launches use the same ordered stream.
macro_rules! launch {
    ($b:ident, $name:literal, $n:expr, $($arg:expr),+ ) => {{
        let mut launch=$b.s.launch_builder(&$b.funcs[$name]);
        $(launch.arg($arg);)+
        unsafe { launch.launch(launch_config($n)) }.context($name)?;
    }};
}
fn load_kernels(names: &[&'static str]) -> Result<(Arc<CudaStream>, Functions)> {
    let ctx = CudaContext::new(0).context("opening NVIDIA device 0")?;
    let module = ctx
        .load_module(Ptx::from_src(include_str!(env!("FEA_PTX"))))
        .context("loading Rust PTX")?;
    let mut funcs = HashMap::new();
    for &name in names {
        funcs.insert(name, module.load_function(name)?);
    }
    Ok((ctx.default_stream(), funcs))
}

impl Gpu {
    pub fn new(g: Grid) -> Result<Self> {
        let (s, funcs) = load_kernels(&[
            "lift",
            "state",
            "residual",
            "linearize",
            "cg_start",
            "cg_apply",
            "cg_update",
            "cg_direction",
            "trial",
            "energy",
            "reduce",
        ])?;
        let n = g.nodes();
        let e = g.elements();
        let vecs = || s.alloc_zeros::<Dev<V>>(n);
        let result = Self {
            g: Dev(g),
            funcs,
            s: s.clone(),
            u: vecs()?,
            base: vecs()?,
            force: vecs()?,
            r: vecs()?,
            p: vecs()?,
            z: vecs()?,
            ap: vecs()?,
            dx: vecs()?,
            states: s.alloc_zeros(e)?,
            rows: s.alloc_zeros(72 * n)?,
            diag: s.alloc_zeros(n)?,
            metric: s.alloc_zeros(e.max(n))?,
            partial: s.alloc_zeros(e.max(n).div_ceil(256))?,
        };
        s.synchronize()?;
        Ok(result)
    }
    fn reduce(&mut self, n: usize, min: bool) -> Result<f64> {
        let mut count = n as u32;
        let flag = u32::from(min);
        let mut in_metric = true;
        while count > 1 {
            let groups = count.div_ceil(256);
            let lanes = groups as usize * 32;
            if in_metric {
                launch!(
                    self,
                    "reduce",
                    lanes,
                    &count,
                    &flag,
                    &self.metric,
                    &mut self.partial
                );
            } else {
                launch!(
                    self,
                    "reduce",
                    lanes,
                    &count,
                    &flag,
                    &self.partial,
                    &mut self.metric
                );
            }
            count = groups;
            in_metric = !in_metric;
        }
        let source = if in_metric {
            &self.metric
        } else {
            &self.partial
        };
        let mut scalar = [0.];
        self.s.memcpy_dtoh(&source.slice(..1), &mut scalar)?;
        Ok(scalar[0])
    }
}
impl Backend for Gpu {
    fn lift(&mut self, delta: f64) -> Result<()> {
        launch!(self, "lift", self.g.0.nodes(), &self.g, &mut self.u, &delta);
        Ok(())
    }
    fn evaluate(&mut self, fraction: f64) -> Result<(f64, f64)> {
        let g = self.g.0;
        launch!(
            self,
            "state",
            g.elements(),
            &self.g,
            &self.u,
            &mut self.states,
            &mut self.metric
        );
        let min = self.reduce(g.elements(), true)?;
        launch!(
            self,
            "residual",
            g.nodes(),
            &self.g,
            &self.states,
            &fraction,
            &mut self.force,
            &mut self.metric
        );
        Ok((self.reduce(g.nodes(), false)?.sqrt(), min))
    }
    fn linearize(&mut self) -> Result<()> {
        launch!(
            self,
            "linearize",
            self.g.0.nodes(),
            &self.g,
            &self.states,
            &mut self.rows,
            &mut self.diag
        );
        Ok(())
    }
    fn cg_start(&mut self) -> Result<f64> {
        let n = self.g.0.nodes();
        launch!(
            self,
            "cg_start",
            n,
            &self.g,
            &self.force,
            &self.diag,
            &mut self.r,
            &mut self.p,
            &mut self.dx,
            &mut self.metric
        );
        self.reduce(n, false)
    }
    fn cg_apply(&mut self) -> Result<f64> {
        let n = self.g.0.nodes();
        launch!(
            self,
            "cg_apply",
            n,
            &self.g,
            &self.rows,
            &self.p,
            &mut self.ap,
            &mut self.metric
        );
        self.reduce(n, false)
    }
    fn cg_update(&mut self, alpha: f64) -> Result<f64> {
        let n = self.g.0.nodes();
        launch!(
            self,
            "cg_update",
            n,
            &self.g,
            &alpha,
            &self.ap,
            &self.p,
            &self.diag,
            &mut self.dx,
            &mut self.r,
            &mut self.z,
            &mut self.metric
        );
        self.reduce(n, false)
    }
    fn cg_direction(&mut self, beta: f64) -> Result<()> {
        launch!(
            self,
            "cg_direction",
            self.g.0.nodes(),
            &self.g,
            &beta,
            &self.z,
            &mut self.p
        );
        Ok(())
    }
    fn save_base(&mut self) -> Result<()> {
        self.s.memcpy_dtod(&self.u, &mut self.base)?;
        Ok(())
    }
    fn trial(&mut self, alpha: f64) -> Result<()> {
        launch!(
            self,
            "trial",
            self.g.0.nodes(),
            &self.g,
            &alpha,
            &self.base,
            &self.dx,
            &mut self.u
        );
        Ok(())
    }
    fn finish(&mut self) -> Result<(Vec<V>, Vec<V>, f64)> {
        let e = self.g.0.elements();
        launch!(self, "energy", e, &self.g, &self.states, &mut self.metric);
        let energy = self.reduce(e, false)? / e as f64;
        let field = |a| -> Result<Vec<V>> {
            Ok(self
                .s
                .clone_dtoh(a)?
                .into_iter()
                .map(|v: Dev<V>| v.0)
                .collect())
        };
        Ok((field(&self.u)?, field(&self.force)?, energy))
    }
}

pub struct TransientGpu {
    g: Dev<Grid>,
    s: Arc<CudaStream>,
    funcs: Functions,
    u: CudaSlice<Dev<V>>,
    nodes: CudaSlice<Dev<Node>>,
    elements: CudaSlice<Dev<Element>>,
    samples: CudaSlice<Dev<Totals>>,
    partial: CudaSlice<Dev<Totals>>,
}

impl TransientGpu {
    pub fn new(g: Grid, plan: &Plan) -> Result<Self> {
        let (s, funcs) = load_kernels(&[
            "dynamic_init",
            "dynamic_stress",
            "dynamic_advance",
            "dynamic_reduce",
        ])?;
        let n = g.nodes();
        let mut backend = Self {
            g: Dev(g),
            funcs,
            u: s.alloc_zeros(n)?,
            nodes: s.alloc_zeros(n)?,
            elements: s.alloc_zeros(g.elements())?,
            samples: s.alloc_zeros(n)?,
            partial: s.alloc_zeros(n.div_ceil(64))?,
            s,
        };
        let rate = plan.initial_rate();
        launch!(
            backend,
            "dynamic_init",
            n,
            &backend.g,
            &plan.density,
            &rate,
            &mut backend.u,
            &mut backend.nodes
        );
        backend.s.synchronize()?;
        Ok(backend)
    }

    fn totals(&mut self) -> Result<Totals> {
        let mut count = self.g.0.nodes() as u32;
        let mut in_samples = true;
        while count > 32 {
            let groups = count.div_ceil(64);
            if in_samples {
                launch!(
                    self,
                    "dynamic_reduce",
                    groups as usize,
                    &count,
                    &groups,
                    &self.samples,
                    &mut self.partial
                );
            } else {
                launch!(
                    self,
                    "dynamic_reduce",
                    groups as usize,
                    &count,
                    &groups,
                    &self.partial,
                    &mut self.samples
                );
            }
            count = groups;
            in_samples = !in_samples;
        }
        let src = if in_samples {
            &self.samples
        } else {
            &self.partial
        };
        let values = self.s.clone_dtoh(&src.slice(..count as usize))?;
        Ok(values
            .into_iter()
            .fold(Totals::EMPTY, |total, b| total.combine(b.0)))
    }
}

impl Dynamics for TransientGpu {
    fn advance(&mut self, step: Step) -> Result<Option<Totals>> {
        let parameters = Dev(step);
        launch!(
            self,
            "dynamic_stress",
            self.g.0.elements(),
            &self.g,
            &step.first,
            &self.u,
            &mut self.elements
        );
        launch!(
            self,
            "dynamic_advance",
            self.g.0.nodes(),
            &self.g,
            &parameters,
            &self.elements,
            &mut self.u,
            &mut self.nodes,
            &mut self.samples
        );
        if step.sample != 0 {
            Ok(Some(self.totals()?))
        } else {
            Ok(None)
        }
    }

    fn fields(self) -> Result<(Vec<V>, Vec<V>)> {
        let u = self
            .s
            .clone_dtoh(&self.u)?
            .into_iter()
            .map(|v| v.0)
            .collect();
        let v = self
            .s
            .clone_dtoh(&self.nodes)?
            .into_iter()
            .map(|n| n.0.velocity)
            .collect();
        Ok((u, v))
    }
}
