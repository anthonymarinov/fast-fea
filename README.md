<img src="assets/icon.svg" width="64" height="64" alt="">

# fast-fea

A Rust prototype for nonlinear structural response histories and finite-strain solid mechanics on CPU and NVIDIA GPUs. The solids backends share FP64 element and material code. The CPU backend uses Rayon. The solids CUDA backend compiles Rust kernels to PTX and keeps nonlinear state, stiffness and Krylov vectors on the GPU.

[Measured benchmarks](benchmarks/RESULTS.md) · [Benchmark runner](benchmarks/run.py) · [Assembly and material model](crates/mechanics/src/lib.rs)

## Run a structural earthquake analysis

This example shakes a three-story frame in two horizontal directions with gravity, rigid floors, P–Δ effects and 12 bilinear beam-end hinges. Use a fresh output directory. Inspect `manifest.json` and `case-0000.json` for convergence, drift, floor acceleration, story shear and hinge histories.

```sh
cargo build --release --locked
target/release/fast-fea --analysis structure --backend cpu \
  --model benchmarks/seismic/s1-nonlinear.json \
  --suite benchmarks/seismic/s1-nonlinear-suite.json --out runs/s1
```

[Model and suite format](benchmarks/seismic/README.md) · [Checked CPU measurements](benchmarks/seismic/MEASUREMENTS.md)

Use [checkpoints](benchmarks/seismic/README.md#recover-a-long-analysis) to resume interrupted histories. The [hybrid CUDA solver](benchmarks/seismic/CUDA.md) reuses the frame factorization and solves smaller systems for the nonlinear rows. Set `"linear_solver": "sparse"` with `--backend cuda` for [blocked sparse solves on larger frames](benchmarks/seismic/BACKSOLVE.md). For frames with a positive definite elastic anchor, use `"linear_solver": "elastic_condensed"` on CPU. CPU remains the default.

[Technical design](docs/seismic/design.md) · [Implementation roadmap](docs/seismic/roadmap.md) · [Industry research and CPU profiles](research/seismic/README.md)

<!-- seismic-benchmarks:start -->

### Earthquake benchmarks

#### A 35-story steel tower under recorded shaking

The [San Francisco tower study](benchmarks/seismic/TOWER.md) uses a research model with **101,150 independent equations**, 64,365 frame members and 560 nonlinear hinges. Both Fast-FEA backends finished all 2,999 Northridge steps without a cutback. Peak story drift was **1.42%** and 560 of 560 hinges yielded.

[Pairing the rotations at each hinge](benchmarks/seismic/PAIRS.md) cut median hybrid CUDA time from **17.31 s to 13.60 s** (21.5% less time) in a separate 200-step tower test with deterioration. Three instrumented launches per build used the same excitation from rest. The largest reduced solve fell from 1,024 to 512 equations.

| Workload | OpenSees CPU (s) | Fast-FEA CPU (s) | Hybrid CUDA (s) |
|---|---:|---:|---:|
| 35 stories, full Northridge record | Not run | 396.95 | 105.45 |
| Same tower, 48 steps around peak acceleration | 662.00 | 14.05 | 5.74 |
| 4 stories, 11 earthquakes (50,943 steps) | 125.46 | 9.93 | 4.93 |

Each entry covers one run through output on a Ryzen 7 3700X and GeForce RTX 5060 Ti (28 December 2026). The full tower runs overlapped on separate CPU cores. The 11-event batch used four workers or four single-threaded OpenSees processes. OpenSees times come from the original checked runs. Other jobs shared this workstation.

Hybrid CUDA was 3.76× faster than CPU on the full record. Independent checks cover floor motion, energy and hinge response. OpenSees verified a separate 0.48 s tower test starting from rest (124 hinges yielded) and all 11 complete records on the smaller frame. The tower approximates a published building. These runs do not validate its seismic safety.

The [same 200-step test with deterioration](benchmarks/seismic/PAIRS.md#other-checked-runs) was repeated once per backend with profiling off. It took **62.20 s on CPU** and **13.75 s on hybrid CUDA**. Halving the time step changed peak drift by 0.26% relative to the coarse result. This checks numerical sensitivity with an experimental hinge law.

![35-story frame and peak interstory drift by floor in both horizontal directions during Northridge](benchmarks/seismic/results/tower-drift.svg)

[Model assumptions, source records and reproduction](benchmarks/seismic/TOWER.md) · [Measurements and validation errors](benchmarks/seismic/results/tower-pairs.json)

#### Comparison with measured steel-frame response

**The simple models miss important behavior.** After calibration on white noise, a two-story linear model underpredicted peak roof acceleration in 12 of 12 RWTH Aachen shake-table earthquake tests. Median absolute peak error was **58.9%**. An independent modal solution agreed with the computed acceleration to within 10⁻⁷ m/s².

The [optional deteriorating hinge](benchmarks/seismic/CYCLIC.md) improved signed moment histories on **9 of 9 reserved steel-column tests**. Median relative L2 error fell from **78.0% to 40.0%**, but median absolute peak error rose from **7.45% to 10.00%**. The replay uses measured rotations and an early fit on each specimen. The three development columns supplied the deterioration parameters. Bilinear hinges remain the default.

On [92 other column tests](benchmarks/seismic/AXIAL.md), using prescribed compression cut median absolute peak-moment error from 20.6% to 14.4% without fitting moment data. **On the 49 cyclic tests alone it rose from 17.0% to 19.1%.** The improvement came mainly from monotonic tests. Compression remains optional.

[Experimental sources, errors and limits on use](benchmarks/seismic/SHAKE_TABLE.md) · [Shake-table scores](benchmarks/seismic/results/shake-table.json) · [Bilinear controls](benchmarks/seismic/results/columns.json) · [All 12 paired replays](benchmarks/seismic/results/cyclic.json)

#### Repeated frame benchmarks

Times are seconds from launch to exit, including gravity and history output. Fast-FEA values in this table are medians of 5 runs on a Ryzen 7 3700X and GeForce RTX 5060 Ti (2026-12-28). **Bold** marks the faster Fast-FEA backend.

| Frame and motion | OpenSees CPU | Fast-FEA CPU | Fast-FEA hybrid CUDA |
|---|---:|---:|---:|
| 5 stories, Ridgecrest | 12.54 | **0.148** | 0.809 |
| 12 stories, three pulses | 46.83 | **0.356** | 0.640 |
| 12 stories, Ridgecrest | 309.57 | 2.159 | **1.905** |
| 48 stories, one pulse | 181.32 | 2.321 | **1.428** |
| 4 × 48-story motions | 193.07 | 3.481 | **1.700** |
| 11 × 12-story motions | 74.53 | **0.711** | 0.898 |

The December 2026 OpenSees 3.8.0 controls used Newton and UmfPack on a Ryzen 7 3700X. The first four rows averaged about one busy core with eight threads requested. The three-pulse row has three OpenSees timings. Other rows have one each. Concurrent suites used one OpenSees process or one Fast-FEA worker per motion.

The current build used modified Newton with `elastic_condensed` on CPU or `sparse` on CUDA. The comparison with OpenSees includes algorithm and implementation differences. Independent verification runs outside the timer.

#### Four histories in parallel

Both solvers get the same four CPU cores. Fast-FEA runs four workers in one process, with one GPU for hybrid CUDA. OpenSees runs four CPU processes with one thread each. Times cover the **whole batch**. The size sweep shows medians of three launches per solver and size. The build history compares Fast-FEA medians of three launches with one OpenSees run on the original workstation.

![Four copies of the 12-story Ridgecrest analysis by build, compared with a fixed four-process OpenSees control.](benchmarks/seismic/results/parallel-history.svg)

The first six executables were replayed on 24 December 2026. Labels show original build dates at equal spacing. The [December 25 repeat](benchmarks/seismic/RESIDENT.md#small-frame-timing-check) checks the effect of other workloads sharing the four cores. **Elastic CPU** marks the switch from LU to an elastic Cholesky anchor. [Trials and build hashes](benchmarks/seismic/results/history.json)

![Whole-batch seconds for CPU, hybrid CUDA and four OpenSees processes as the frame grows from 3 to 48 stories.](benchmarks/seismic/results/frame-scaling.svg)

The size sweep holds the four distinct synthetic motions, time grid and six-by-six bay layout fixed. Each step doubles the story count. [Matched workloads, timings and limitations](benchmarks/seismic/PARALLEL.md) · [OpenSees runs](benchmarks/seismic/results/parallel-controls.json) · [Repeats](benchmarks/seismic/results/parallel-repeats.json)

<details>
<summary>Single-history latency on the 12-story Ridgecrest frame</summary>

![Seconds for one Ridgecrest history. OpenSees used about one CPU core with eight threads requested.](benchmarks/seismic/results/ridgecrest-history.svg)

This measures one analysis per launch. The single OpenSees control used about one busy CPU core. [Build changes](benchmarks/seismic/ROWS.md) · [Thread study](benchmarks/seismic/PIVOTS.md)

</details>

The repeated frame benchmarks have localized yielding. Only the Ridgecrest rows in that table use recorded ground motion. A [separate three-station study](benchmarks/seismic/INITIAL_STRESS.md) tests an optional solver on 96 yielding hinges. Project validation remains open.

[Timings and profiles](benchmarks/seismic/results/current.json) · [OpenSees controls](benchmarks/seismic/PIVOTS.md) · [Suite controls](benchmarks/seismic/FORCES.md) · [Refresh these results](benchmarks/seismic/SETUP.md#refresh-the-readme)

<!-- seismic-benchmarks:end -->

## Run a solve

A CPU build needs stable Rust and Cargo.

```sh
cargo build --release --locked
target/release/fast-fea --backend cpu --threads 8 --case compression --n 28 --load 0.16
```

For CUDA, install the device compiler components once. The host program still builds with stable Rust. The build embeds the generated PTX in the executable. The NVIDIA driver compiles it for the installed device. The build tested here produced PTX 7.0 targeting SM 7.0 and ran on an SM 12.0 GPU. Set `FEA_NIGHTLY` to select an installed, dated nightly for repeatable builds. [Rust NVPTX target documentation](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html)

```sh
rustup toolchain install nightly --profile minimal --component llvm-tools --component llvm-bitcode-linker --target nvptx64-nvidia-cuda
cargo build --release --locked --features cuda
target/release/fast-fea --backend cuda --case twist --n 32 --load 0.55 --steps 2 --field twist.txt
```

Each equilibrium solve prints JSON with strain energy, support reactions, torque about the current end-face centerline, minimum element Jacobian, free residual norm, iteration counts, and setup and solve times. The optional field file has one whitespace-separated displacement triple per node, with zero-based row index `ix + (n+1)*(iy + (n+1)*iz)`. Coordinates in the reference configuration are `(ix,iy,iz)/n`. The process exits with an error on failed convergence. Use `--help` for solver controls.

## Run a transient

Select `--analysis transient` with either backend. The default case is a vibrating, laterally guided unit bar. Static solves still default to twist and two load increments.

```sh
# Free vibration from rest, with one history sample per time step
target/release/fast-fea --analysis transient --case vibration --n 12 --density 1 --duration 1 --steps 200 --sample-every 1 --threads 8
# Compress over half the run, hold the ends, and export both terminal fields
target/release/fast-fea --analysis transient --backend cuda --case compression --n 32 --load 0.06 --ramp-time 0.5 --duration 1 --steps 256 --field u.txt --velocity-field v.txt
# Exact constant-rate shear with initial velocity throughout the cube
target/release/fast-fea --analysis transient --case patch --n 8 --load 0.25 --duration 1 --dt 0.01
```

| Case | Initial condition and drive |
|---|---|
| `vibration` | Rest with axial displacement $u_x=A\sin(\pi x)$, both ends fixed and rollers preventing normal motion on the lateral faces. The default amplitude is 0.001. |
| `patch` | All faces follow $u_y=Axt/T$. Initial velocity $v_y=Ax/T$ throughout gives an exact finite simple shear with zero acceleration. |
| `compression`, `twist` | The bonded end displacements follow a smooth quintic ramp, then hold. The lateral faces are free. `--ramp linear` instead drives the prescribed displacement at constant rate throughout the run, starting the free nodes at rest. |

`--load` sets $A$ for vibration and shear, the shortening fraction for compression, or the final angle in radians for twist. Twist scales the final Cartesian displacement of the end nodes. The smooth ramp uses $10s^3-15s^4+6s^5$ with $s=\min(t/t_r,1)$ and `--ramp-time` defaults to the duration. Use consistent units for density, moduli and time on the unit cube.

- Give any two of `--duration`, `--steps` and `--dt`. A duration and step count set an exact uniform grid. A duration and maximum step size give $N=\lceil T/\Delta t\rceil$ equal steps ending at $T$. A step size and count set $T=N\Delta t$. The default duration is 1.
- With the step size and count omitted, the driver uses a reference limit of $0.35h/\sqrt{(K+4\mu/3)/\rho}$ with $h=1/n$. It rejects a larger actual step. This estimate uses the undeformed material. Severe distortion or rapidly changing loads may require finer steps. The driver checks for inversion throughout the run and reports failure at the next sample.
- The JSON `history` includes time zero, every `--sample-every` steps and the exact terminal state. The default stride is $\lceil N/100\rceil$. Each sample includes the displacement and integer-time velocity at grid index $(\lfloor n/2\rfloor,\lfloor n/2\rfloor,\lfloor n/2\rfloor)$, the resultant reaction and axial torque at $x=1$ including boundary inertia, the running minimum Jacobian, kinetic and strain energies, and boundary work. `energy_balance` is the change in total mechanical energy minus external work.
- `--field` and `--velocity-field` write separate final displacement and velocity files in x-fastest order. The initial and terminal samples use the physical velocities at those times.

The explicit integrator assigns one quarter of each reference tetrahedron's mass to each vertex. It evaluates first Piola stress once per element, gathers nodal forces, then advances free velocities at half steps and displacements at full steps. The first and last half kicks synchronize velocities. Boundary work combines trapezoidal integration of the internal forces along prescribed displacements with the change of constrained kinetic energy. The CUDA loop launches stress and nodal update kernels on one stream. Only reduced diagnostics cross to the CPU at sample times, with full fields copied after the final step. [Shared update](crates/mechanics/src/dynamics.rs) · [Time integration](src/transient.rs)

## Mechanics and parallel implementation

The unit cube has six linear tetrahedra per grid cell and three displacement degrees of freedom per node. The constitutive law uses the deformation gradient $F$, volume ratio $J=\det F>0$, shear modulus $\mu$, and bulk modulus $K$. The strain energy per unit reference volume is

$$
W(F)=\frac{\mu}{2}\left(J^{-2/3}F:F-3\right)+\frac{K}{2}(J-1)^2.
$$

The code evaluates the first Piola stress and its consistent tangent analytically. Both are constant within a P1 tetrahedron. The CalculiX reference uses C3D4 elements with neo-Hookean parameters $C_{10}=\mu/2$ and $D_1=2/K$. NGSolve differentiates the energy independently. [CalculiX hyperelastic definitions](https://github.com/calculix/cae/blob/master/doc/HYPERELASTIC.html) · [NGSolve nonlinear elasticity](https://docu.ngsolve.org/latest/i-tutorials/wta/elasticity.html)

- **Assembly.** Each worker owns a node and gathers its incident element contributions. Lattice coordinates determine connectivity. The symmetric tangent stores eight 3×3 blocks per node, comprising the diagonal and seven forward neighbors. Transposes supply the other seven neighbors. Assembly uses ordinary writes, and each matrix-vector product reads a fixed stencil.
- **Memory layout.** The CPU stores blocks together by nodal row. The GPU stores each block coefficient contiguously across nodes for coalesced reads. The Newton and PCG controllers share stopping and acceptance rules. CUDA kernels perform element updates, assembly, stencil products, preconditioning, vector updates, and reductions. During iterations only convergence and step-length scalars cross back to the host. CPU reductions can accumulate in different orders as work is scheduled. The parity tests check numerical tolerances.
- **Nonlinear solve.** Prescribed Cartesian displacements advance in equal increments. Newton corrections use block-Jacobi PCG on free degrees of freedom. Backtracking checks both the residual decrease and the positivity of every element Jacobian. The free-force stopping threshold is `tol * mu / n` for this nondimensional unit specimen. The PCG stopping threshold is relative to the initial preconditioned residual norm.
- **Cases.** Compression shortens the cube between two bonded ends. Twist rotates the right end about the x axis and holds the left end fixed. Both have traction-free lateral faces. The load path for twist linearly ramps the final end displacements. Two additional all-face Dirichlet cases test simple shear and a manufactured quadratic displacement with its consistent body force.

The solids path targets homogeneous compressible material, structured cube meshes, and stable equilibrium paths. Arbitrary mesh import, contact, history-dependent materials, mixed elements for near-incompressibility, and continuation through buckling would require additional formulations. PCG can exit on an indefinite tangent. The equilibrium CPU working arrays take approximately 184 bytes per tetrahedron plus 840 bytes per node. The transient CPU arrays use 88 bytes per tetrahedron plus 64 bytes per node before output buffers. CUDA adds reduction scratch storage.

## Test accuracy

```sh
cargo test --release --locked --workspace
cargo test --release --locked --workspace --features cuda
# Optional heavy test on CUDA. Omit --features cuda to run on eight CPU threads.
cargo test --release --locked --features cuda --test transient million_element_time_refinement -- --ignored --nocapture
```

The optional test runs the same 1,053,696-element compression with 400, 800 and 1,600 steps. It checks that the differences between successive terminal displacement and velocity fields and the peak energy imbalance decrease at approximately second order as the time step halves.

The fast suite checks each of the following.

- Structural beam and truss mechanics, constraints, finite modes, implicit time integration, nonlinear rollback, concurrent records and [OpenSees frame histories](benchmarks/seismic/README.md#checked-examples).
- The material response under uniform dilation and superposed rigid rotation.
- Every stress component against the energy derivative and each tangent component against a centered stress derivative.
- The assembled global stiffness action and internal work against finite differences of forces and energy.
- Every nodal displacement, the resultant end force, and total energy on two small NGSolve reference specimens. These checked-in fields run in the ordinary Rust test suite. Regenerate them with `.venv/bin/python benchmarks/reference_fixture.py`.
- A finite simple-shear patch, zero loading, support equilibrium, load-step independence, CPU thread-count agreement, and full-field CPU/CUDA agreement.
- Newton backtracking under 45% compression, invalid Jacobians, and forced Newton and PCG iteration-limit failures.
- Transient checks cover the guided bar's small-strain frequency, spatial and temporal refinement, energy drift, exact finite shear, moving and held grips, the boundary mass contribution to reaction and work, invalid steps and inverted states. They compare every final displacement and velocity across thread counts and CUDA, along with the sampled histories.
- An independent NumPy displacement recurrence scatters forces from explicit tetrahedral connectivity for a nonlinear transient twist. The Rust tests compare the terminal fields, both energies and reaction against the [stored result](tests/reference/transient-twist-n3.json). The reference fixture command above regenerates both sets of fields.
- The manufactured field $u=(0,A x^2,0)$ with body force $b=(8\mu A^2 x/3,-2\mu A,0)$. Refinement from 4 to 8 to 16 cells per side must recover second-order displacement and first-order gradient convergence. A non-equilibrium interior predictor exercises the solver. The test integrates the squared errors over the tetrahedra.

The external benchmarks use a tighter nonlinear tolerance of 1e-11 to resolve differences in the resultant support force. The runner also recomputes Jacobians, energy, internal forces, and torque directly from the exported displacements with NumPy. It checks boundary values, free equilibrium, reaction forces, and full-field errors before recording a timing sample.

## Run the benchmarks

Use a Linux host and a release binary. The external comparisons use CalculiX `ccx` and a Python environment with NGSolve. On this workstation the prepared CalculiX executable is available as `.tools/ccx-run`. On another machine pass the path to a local `ccx` or put it on `PATH`. The measurements used the Debian 2.23-1 amd64 CalculiX build. The Python dependencies are pinned. [Debian CalculiX package archive](https://deb.debian.org/debian/pool/main/c/calculix-ccx/)

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r benchmarks/requirements.txt
.venv/bin/python -m unittest discover -s benchmarks -p 'test_*.py'
# Explicit dynamics on four cases, including independent field and work checks
.venv/bin/python benchmarks/run.py --analysis transient --threads 8 --cpus 0,1,2,3,4,5,6,7 --out runs/transient.json
# Million-element ramp and hold
.venv/bin/python benchmarks/run.py --analysis transient --cases compression --n 56 --steps 400 --solvers cpu,cuda --threads 8 --cpus 0,1,2,3,4,5,6,7 --out runs/transient-million.json
# Quick cross-solver check
.venv/bin/python benchmarks/run.py --ccx .tools/ccx-run --n 5 --repeats 1 --out runs/smoke.json
# Production cases with iterative references
.venv/bin/python benchmarks/run.py --ccx .tools/ccx-run --solvers cpu,cuda,ngsolve-cg,calculix-cg,cpu1 --threads 8 --cpus 0,1,2,3,4,5,6,7 --out runs/iterative.json
# Direct reference solvers
.venv/bin/python benchmarks/run.py --ccx .tools/ccx-run --solvers cpu,cuda,ngsolve,calculix,cpu1 --out runs/direct.json
# Million-element CPU and GPU stress case
.venv/bin/python benchmarks/run.py --cases twist --n 56 --solvers cpu,cuda --out runs/stress.json
# Single independent solve per reference engine on the same million-element mesh
.venv/bin/python benchmarks/run.py --ccx .tools/ccx-run --cases twist --n 56 --repeats 1 --solvers cpu,ngsolve-cg,calculix-cg --out runs/stress-references.json
```

The transient benchmark defaults to 256 time steps, unit density and a duration of 1. The driven cases hold after time 0.5. The runner independently reconstructs strain energy, lumped kinetic energy and final reactions and torque. It checks the sampled energy balance against 0.5% of peak mechanical energy. For CPU-only transient runs select `--solvers cpu,cpu1`. The summary and slowdown checks accept both analysis modes and reject comparisons across modes.

For a CPU-only equilibrium comparison use `--solvers cpu,ngsolve-cg,calculix-cg,cpu1`. Use `--threads` and `--cpus` to control worker count and inherited CPU affinity. The recorded runs used eight workers and `--cpus 0,1,2,3,4,5,6,7`, one logical CPU per physical core on this host. The driver rotates execution order between repetitions. It saves per-run logs and the last displacement field for each solver and case under `runs/benchmark` and writes the raw samples to the requested JSON file. `--work` selects another scratch directory.

```sh
python3 benchmarks/summary.py runs/transient.json --baseline benchmarks/results/transient.json
python3 benchmarks/summary.py runs/iterative.json
python3 benchmarks/summary.py runs/iterative.json --baseline benchmarks/results/iterative.json --max-slowdown 0.15
```

The optional performance gate compares median process wall times on matching hardware, meshes, loads, thread settings, and tolerances. Choose the slowdown threshold for the noise of the target machine. The correctness gates run on every timed solution independently of that threshold.
