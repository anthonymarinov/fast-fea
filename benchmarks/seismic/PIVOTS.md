# OpenSees CPU use and the cost of nonlinear frame updates

On a 12-story frame under the recorded Ridgecrest motion, OpenSees took **309.57 s** with eight physical CPU cores available. The new Fast-FEA CPU solver took **2.217 s** and hybrid CUDA took **2.102 s**. CUDA saved **5.2%** relative to the stronger CPU solver. Comparing only OpenSees with CUDA would attribute far too much of the difference to hardware.

These are example buildings with localized yielding, rigid diaphragms and P–Δ effects. Two cases use recorded accelerations. No model has been calibrated to a particular building. A project with distributed plasticity, many changing equations, complex constraints or frequent step cuts may behave differently.

## How many CPUs did OpenSees use?

The [previous individual histories](FORCES.md#reproduce) ran in one OpenSeesPy process pinned to one CPU, with math library thread limits of one. The simultaneous suites used four or eleven independent processes with one motion per process. OpenSees ran on **CPU** in both experiments. The Fast-FEA hybrid path uses a CPU for the integrator, nonlinear state, assembly, residual and verification, plus an NVIDIA GPU for linear algebra.

For this follow-up we reran the same 12-story, 270-step pulse train. We set the OpenSees thread count and checked [getNumThreads](https://openseespydoc.readthedocs.io/en/latest/src/getNumThreads.html). We also set OpenMP, OpenBLAS and MKL thread limits before importing OpenSeesPy. Affinity was CPU 3 or CPUs 0–7, one logical CPU per physical core. Each row used full Newton and completed 1,051 dynamic iterations.

| OpenSees system | Numberer | Requested threads | Runs | Process time, s | Mean cores during history |
|---|---|---:|---:|---:|---:|
| [UmfPack](https://opensees.github.io/OpenSeesDocumentation/user/manual/analysis/system/Umfpack.html) | RCM | 1 | 3 | 46.631 | 0.996 |
| UmfPack | RCM | 8 | 3 | 46.834 | 0.996 |
| UmfPack | Plain | 8 | 1 | 47.079 | 0.996 |
| [SuperLU](https://opensees.github.io/OpenSeesDocumentation/user/manual/analysis/system/SuperLU.html) | Plain | 8 | 1 | 63.842 | 0.996 |

The [comparison driver](opensees_compare.py) divides process CPU seconds across all threads by elapsed seconds over gravity, transient analysis and response extraction. Aggregate CPU time can exceed wall time. The figures above are medians of those per-run ratios. OpenSees accepted eight threads but averaged about one busy core on this build and workload. The difference between the RCM medians was just 0.4%. The solver and ordering probes are single observations. Other builds, parallel solvers or domain decompositions need their own measurements.

A separate three-run Fast-FEA replay used the exact same CPU masks and library thread limits as each OpenSees group. The CPU solver took 0.385 s pinned to one core and 0.379 s with eight available. Hybrid CUDA took 0.858 and 0.832 s. Both backends averaged 0.99–1.00 busy host cores. Here the CPU measurement covers the entire child process via `getrusage`, including startup and driver work. It cannot measure GPU utilization. The main timing series below used the same eight-core mask with host math library limits of one for Fast-FEA.

[All OpenSees controls and signed response checks](results/pivots-single-long.json) · [Fast-FEA host thread controls](results/pivots-affinity.json)

## Matched single motions

Times in seconds cover process launch through exit, including input, gravity, analysis, response collection, JSON output and shutdown. Independent validation and profiling are outside this timer. The main table uses the eight-core CPU set, OpenSees Newton with UmfPack and RCM, and Fast-FEA adaptive modified Newton with one history worker. Fast-FEA times are medians of three fresh processes. OpenSees has one fresh process per row except the three-pulse case, which has three. The links include unrounded times, response hashes, iteration counts and errors.

| Frame and input | Equations | Steps | OpenSees | Elastic CPU | Hybrid CUDA | OpenSees / CPU | OpenSees / CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|
| [5 stories, Ridgecrest](results/pivots-recorded.json) | 170 | 2,201 | 12.538 | **0.156** | 1.003 | 80.3× | 12.5× |
| [12 stories, three pulses](results/pivots-single-long.json) | 1,848 | 270 | 46.834 | **0.380** | 0.812 | 123.1× | 57.7× |
| [12 stories, Ridgecrest](results/pivots-recorded-frame.json) | 1,848 | 2,201 | 309.571 | 2.217 | **2.102** | 139.6× | 147.3× |
| [48 stories, one pulse](results/pivots-single-wide.json) | 12,000 | 90 | 181.324 | 2.416 | **1.887** | 75.1× | 96.1× |

The 48-story example gained **1.28×** from the hybrid path over the elastic CPU path. At the same equation count, the 12-story frame switches from a CPU win on 270 steps to a small CUDA win on 2,201 steps. Model size alone is a poor dispatch rule. The two Fast-FEA implementations also differ in sparse ordering and factor storage, so this comparison estimates the benefit of selecting a backend for a workload.

### Full Newton control

Each solver uses the same frame, mass, gravity, damping, simultaneous horizontal inputs, time grid and requested outputs. OpenSees checks displacement increments at 10⁻¹². Fast-FEA checks force equilibrium per equation with 10⁻⁷ absolute and 10⁻¹² relative allowances. Its adaptive strategy refreshes on a hinge branch change or slow residual reduction. Its full Newton strategy refreshes on every correction. Neither forces the predictors or convergence criteria to be identical. [Earlier fixed-tangent OpenSees attempts](FORCES.md#how-much-does-the-newton-choice-matter) failed to finish and remain excluded.

| Fast-FEA with full Newton, median of three | Elastic CPU, s | Hybrid CUDA, s |
|---|---:|---:|
| 5 stories, Ridgecrest | **0.153** | 0.995 |
| 12 stories, three pulses | **0.395** | 0.873 |
| 12 stories, Ridgecrest | 2.250 | **2.193** |
| 48 stories, one pulse | 2.854 | **1.998** |

## What changed

* **GPU corrections.** The [projection kernel](../../kernels/src/structure.rs) traces the checked LU swaps in reverse for each output row, forming the permuted reduced load directly. At up to 256 active rows, two cuBLAS triangular solves replace GETRS. Larger systems retain GETRS to bound the work of replaying swaps. The [solver](../../src/structure/cuda/update.rs) still checks every GETRF status. Both branches check the recovered correction against the full sparse equations.
* **CPU corrections.** The new opt-in `"linear_solver": "elastic_condensed"` factors the symmetric elastic effective stiffness by sparse Cholesky and includes the nonlinear change from the first correction. The [reduced matrix](../../src/structure/condensed.rs) can be nonsymmetric and still uses partial-pivoting LU. A nonpositive anchor fails explicitly. Both CPU condensation modes now share a sparse row traversal across four influence columns. Defaults are unchanged.
* **Host work.** [Story shear recovery](../../src/structure/model.rs) precomputes the terms needed for the horizontal forces. Rigid offsets and coupled stiffness use the full member calculation. Finite-value checks traverse every entry without an early exit. No equation, time sample or requested channel is dropped.

We rotated the launch order of both builds and the new CPU control. The baseline is `d35acaa`. The updated solver is `169cb7c`. CPU LU denotes the existing `condensed` mode. The CUDA comparison uses the same explicit `sparse` setting in both builds.

| Frame and input | Prior CPU LU, s | New CPU LU, s | Prior CUDA, s | New CUDA, s | CUDA time saved |
|---|---:|---:|---:|---:|---:|
| 5 stories, Ridgecrest | 0.203 | 0.185 | 1.075 | 1.003 | 6.7% |
| 12 stories, three pulses | 0.987 | 0.842 | 0.830 | 0.812 | 2.2% |
| 12 stories, Ridgecrest | 6.051 | 5.221 | 2.330 | 2.102 | 9.8% |
| 48 stories, one pulse | 7.347 | 6.756 | 2.020 | 1.887 | 6.6% |

The three-pulse CUDA ranges overlap. That small median change is inconclusive. For the other three cases every new CUDA time was below every baseline time. The larger CPU gains in the main table also reflect the change of anchor.

### Where the time went

The recorded 12-story CUDA profile issued **6,018** reduced solves. Status reads fell from **9,287 to 3,269**, exactly the number of factorization checks still required. Solving and checking corrections fell from 632.8 to 571.9 ms, including 226.8 ms of full-equation checks in the new build. Response recovery fell from 151.3 to 56.2 ms. On 48 stories the solve phase barely moved, while recovery fell from 126.9 to 27.8 ms. These are individual instrumented runs. Their differences need not add up to the uninstrumented median change.

The [Nsight Systems replays](results/pivots-traces.json) on the 12-story recorded case show device-to-host copies falling from 15,306 to 9,288. All 6,018 separate row-swap kernel launches disappeared. The projection kernel took 50.9 ms instead of 37.3 ms, while the old row swaps alone cost 24.3 ms. The number of explicit stream synchronizations stayed at 9,289. The 3,269 pivot kernels still cost 165.1 ms. Traced GPU durations exclude host work and cannot be summed with overlapping CPU phases.

## Concurrent suites

Three alternating runs compared the new elastic CPU solver with sparse CUDA, one worker per motion. Each group reads the model and writes all requested histories. Checked time adds reading and verifying each result against the archived OpenSees responses. The [suite data](results/pivots-suites.json) record both times.

| Suite | CPU, s | CUDA, s | Checked CPU, s | Checked CUDA, s |
|---|---:|---:|---:|---:|
| Four 48-story motions | 3.755 | **1.913** | 3.916 | **2.076** |
| Eleven 12-story motions, three pulses each | **0.836** | 1.062 | **1.192** | 1.416 |

CUDA achieved **1.89×** on the checked four-motion suite. The CPU solver won the eleven-motion suite. The [earlier OpenSees process groups](FORCES.md#concurrent-suites) took 193.07 s and 74.53 s respectively, one run each. Those are historical context. The new suites used the same CUDA input hashes. The elastic CPU solver uses a different anchor from the one involved in an [unresolved rejection on the previous CPU LU path](CORRECTIONS.md#cpu-repeatability).

A separate seven-pair CUDA experiment alternated which executable started first. On the 48-story suite the median fell from 2.173 to 1.998 s (8.0%, seven of seven pairs faster). On the 12-story suite it fell from 1.044 to 1.024 s (1.9%, six of seven pairs faster, overlapping ranges). The first three-run experiment and this seven-pair experiment are separate timing samples.

## Validation

The [comparison gate](measure.py) checks every reporting time, signed joint motion and acceleration, story drift and shear, spring rotation and moment, and monotone dissipation. It rejects a changed step grid, cutbacks and incomplete motions. The [comparison driver](opensees_compare.py) verifies model, input and output hashes and rejects mixed solver, ordering, thread or affinity settings in an OpenSees median. No timed CUDA history used a full factorization retry.

* The original CPU LU and CUDA results each retain their previous numerical hashes across the four individual modified Newton cases. These hashes include accepted steps, cutbacks and factor counts. Switching anchors can change rounding, so the new CPU method is checked independently against OpenSees and for repeatability.
* [Ridgecrest refinement](results/pivots-refinement.json) compares both CPU solvers and CUDA against OpenSees at 10, 5, 2.5 and 1.25 ms, keeping the reporting grid fixed. All twelve analyses reported 16 yielded hinges. The largest normalized channel error was 4.79 × 10⁻¹¹. Absolute per-sample tolerances also apply.
* [Direct solve tests](../../src/structure/condensed.rs) exercise changing row sets through 257 rows, a nonsymmetric first update and failed pivots. [CUDA tests](../../src/structure/cuda.rs) force repeated swaps against the same pivot position. [Integration tests](../../tests/structure.rs) cover both Newton strategies, failed gravity cases, cutbacks and checkpoint recovery through hinge reversal.
* CPU and CUDA release suites passed, along with the separate million-element refinement test. Compute Sanitizer memcheck, synccheck and initcheck each passed four tests covering the pivot permutation, varying ranks, graph replay and singular recovery.

## Next measurement

On the larger frame, profile how much time the sparse anchor and pivoted update consume as the number of changing rows grows. Measure whether batching independent small factorizations can reduce submission overhead without hiding a failed pivot. For short motions, measure context and setup costs amortized over repeated records. Use the fastest checked CPU path for each workload and keep the [project pilot gate](../../docs/seismic/roadmap.md#benchmark-protocol) open.

## Reproduce

Measured on 21 December 2026 on Linux x86-64 with a Ryzen 7 3700X, RTX 5060 Ti 16 GB, driver 620.85.02, Rust 1.100.1, and OpenSeesPy 3.8.0.0 (OpenSees 3.8.0) on Python 3.12.12. CUDA kernels had been loaded before timing, so the first installation's PTX compilation cost is excluded. Each process still starts a new CUDA context. The machine was shared. Some OpenSees trials overlapped compilation or probes. Clocks, background load and filesystem caches were uncontrolled. Small differences warrant more trials on a dedicated host.

Use the [OpenSees environment](README.md#verification-and-timing), a fresh output directory and the CPU masks appropriate to the machine. Set `OLD` to a release CUDA binary built at `d35acaa`. The following example runs both Fast-FEA Newton variants, reuses freshly generated independent responses for timing and launches new OpenSees controls. The published three-pulse case used the matching first response from a previously generated eleven-motion suite.

```sh
set -eu
cargo build --release --locked --features cuda
PY=.venv-seismic/bin/python
BIN=target/release/fast-fea
Q=runs/pivot-reproduction
mkdir -p "$Q"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0-7 "$PY" benchmarks/seismic/scale.py --stories 12 --bays 6 --pulses 3 \
  --compare-active --elastic-cpu --repeat 3 --newton modified --baseline-binary "$OLD" \
  --binary "$BIN" --out "$Q/modified"
taskset -c 0-7 "$PY" benchmarks/seismic/scale.py --stories 12 --bays 6 --pulses 3 \
  --compare-active --elastic-cpu --repeat 3 --newton full --binary "$BIN" \
  --reference "$Q/modified/reference.json" --out "$Q/full"
for n in 1 8; do
  mask=3
  if [ "$n" = 8 ]; then mask=0-7; fi
  taskset -c "$mask" "$PY" benchmarks/seismic/opensees_compare.py --threads "$n" \
    --experiment "$Q/modified" "$Q/full" --repeat 3 --out "$Q/ops-$n"
  OMP_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n MKL_NUM_THREADS=$n \
    taskset -c "$mask" "$PY" benchmarks/seismic/scale.py --stories 12 --bays 6 --pulses 3 \
    --compare-active --elastic-cpu --repeat 3 --binary "$BIN" \
    --reference "$Q/modified/reference.json" --out "$Q/mask-$n"
  "$PY" benchmarks/seismic/opensees_compare.py --experiment "$Q/mask-$n" \
    --reuse "$Q/ops-$n"/Newton-* --out "$Q/control-$n"
done
"$PY" benchmarks/seismic/block_profile.py --experiment "$Q/modified" \
  --binary "$BIN" --baseline-binary "$OLD" --out "$Q/trace"
```

Use `--threads 8 --numberer Plain --system SuperLU` or `--system UmfPack` with Plain for the alternative controls. For the other frames, substitute the corresponding inputs in both scale commands. The five-story recorded case already includes its reference.

| Case | Inputs to scale.py |
|---|---|
| Irregular five-story | `--recorded` |
| Twelve-story recorded | `--recorded --stories 12 --bays 6 --reference tests/reference/seismic/frame-12-6-ridgecrest.json.gz` |
| Forty-eight-story pulse | `--stories 48 --bays 8 --reference tests/reference/seismic/frame-48-8.json.gz` |

For concurrent runs use [the suite commands](FORCES.md#reproduce) with the new binaries. For the three-run comparison, omit `--baseline-binary` and `--cuda-only` and pass `--cpu-solver elastic_condensed --cuda-solver sparse --repeat 3`. For step refinement run `refine.py --cuda` and then `refine.py --cpu-solver elastic_condensed` with the same `--references` directory and separate output directories.
