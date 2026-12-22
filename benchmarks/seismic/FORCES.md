# Nonlinear frame performance against OpenSees

The 12-story frame under recorded Ridgecrest motion took **308.76 s in OpenSees Newton**, **5.96 s in Fast-FEA on CPU** and **2.31 s in Fast-FEA on hybrid CUDA**. The OpenSees figure is one fresh process. Both Fast-FEA figures are medians of three. On this example, the specialized CPU solver already accounts for a large part of the difference. CUDA provided a further **2.58×** over that CPU path. The previous CUDA release took 2.51 s, so the force evaluation change saved **7.7%** of the complete process time.

These are synthetic steel frames. Two use [recorded excitation](ACTIVE_ROWS.md#recorded-motion-and-independent-checks). The timings characterize these particular models, solver settings and outputs on one workstation. They do not establish a speedup for a calibrated project, a tuned OpenSees installation or general nonlinear finite elements.

## Single motions

Each row uses the same model, gravity, Rayleigh coefficients, simultaneous horizontal accelerations, step size and requested response channels across implementations. Times are elapsed seconds from launching a fresh process through exit, including input, model construction, gravity, transient analysis, response extraction, JSON output and shutdown. Verification runs separately. The ratios divide OpenSees time by Fast-FEA time using unrounded values.

| Frame and motion | Equations | Steps | OpenSees Newton | Fast-FEA CPU | Fast-FEA CUDA | OpenSees / CPU | OpenSees / CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|
| [5 stories, Ridgecrest](results/forces-recorded-comparison.json) | 170 | 2,201 | 12.816 | **0.201** | 1.035 | 63.9× | 12.4× |
| [12 stories, three pulses](results/forces-single-long-comparison.json) | 1,848 | 270 | 49.374 | 0.988 | **0.830** | 50.0× | 59.5× |
| [12 stories, Ridgecrest](results/forces-recorded-frame-comparison.json) | 1,848 | 2,201 | 308.761 | 5.959 | **2.314** | 51.8× | 133.4× |
| [48 stories, one pulse](results/forces-single-wide-comparison.json) | 12,000 | 90 | 182.472 | 7.497 | **2.005** | 24.3× | 91.0× |

Fast-FEA uses CPU condensation or a CPU/GPU sparse solve with adaptive modified Newton. The 5-story frame is small enough that CPU finished **5.16×** as fast as CUDA. For the 48-story frame the hybrid solver ran **3.74×** as fast as CPU. The GPU updates only part of the calculation. The integrator, nonlinear effects, force products and full-equation verification run on the host.

The first two rows used three OpenSees processes each, with ranges of 12.595–12.888 s and 47.611–50.989 s. The last two used **one OpenSees process each**. The linked files include all wall samples, iterations, factor counts, separate OpenSees analysis timers and numerical hashes. The two single observations give no estimate of run-to-run spread.

### How much does the Newton choice matter?

The [OpenSeesPy driver](opensees_run.py) calls the same [reference model builder](reference.py) as the archived tests. It uses transformation constraints, RCM, UmfPack, ten full Newton gravity increments, Newmark with γ = 0.5 and β = 0.25, and [Newton](https://opensees.github.io/OpenSeesDocumentation/user/manual/analysis/algorithm/Newton.html) with [NormDispIncr](https://opensees.github.io/OpenSeesDocumentation/user/manual/analysis/test/NormDispIncr.html) at 10⁻¹² with 30 iterations allowed. OpenSees uses the current tangent on the full Newton path. Fast-FEA checks force equilibrium per equation with an absolute allowance of 10⁻⁷ and relative allowance of 10⁻¹². Its predictor, tangent updates and convergence checks differ from OpenSees.

We reran both Fast-FEA backends with full Newton to isolate the impact of tangent reuse. The OpenSees dynamic timer sums calls to `analyze` and excludes gravity and Python response extraction. The Fast-FEA times below are **whole processes**. All ratios use whole processes on both sides.

| Case | OpenSees dynamic calls, s | OpenSees iterations | Fast-FEA full CPU, s | Fast-FEA full CUDA, s | Full CUDA corrections | OpenSees / full CUDA |
|---|---:|---:|---:|---:|---:|---:|
| [5-story Ridgecrest](results/forces-full-recorded.json) | 12.253 | 6,796 | 0.203 | 1.046 | 4,896 | 12.3× |
| [12-story pulses](results/forces-full-single-long.json) | 47.825 | 1,051 | 1.028 | 0.882 | 756 | 56.0× |
| [12-story Ridgecrest](results/forces-full-recorded-frame.json) | 305.283 | 6,986 | 5.901 | 2.329 | 5,072 | 132.6× |
| [48-story pulse](results/forces-full-single-wide.json) | 167.773 | 328 | 7.892 | 2.091 | 281 | 87.3× |

On the 12-story Ridgecrest case, full Newton increased Fast-FEA CUDA factorizations from 3,250 to 5,072, while corrections fell from 5,999 to 5,072. The overall time changed by less than 1%. Most of the gap with OpenSees persists with full Newton. OpenSees spent 305.28 of 308.76 s inside dynamic analysis calls, leaving little scope for interpreter startup or output to explain the gap. The specialization to elastic beams, P–Δ and localized hinge updates matters when interpreting these results. This experiment does not isolate the contribution of each solver difference.

We also tried [OpenSees ModifiedNewton](https://opensees.github.io/OpenSeesDocumentation/user/manual/analysis/algorithm/ModifiedNewton.html), which keeps the first tangent for the whole step. Fast-FEA refreshes on a hinge branch change or slow residual reduction. All eight OpenSees ModifiedNewton attempts stopped at the convergence test on the fixed grid, including reruns allowing 200 iterations at the original tolerance. The table gives simulated time at the failed step. **No incomplete run enters a timing ratio.** The [failure record](results/forces-modified-failures.json) gives step indices, norms and input hashes. Other algorithms, tolerances or substepping may work.

| Case | 30 iterations | 200 iterations |
|---|---:|---:|
| 5-story Ridgecrest | 5.59 s | 5.76 s |
| 12-story pulses | 0.52 s | 0.62 s |
| 12-story Ridgecrest | 3.77 s | 3.80 s |
| 48-story pulse | 0.52 s | 0.62 s |

## What the new code saves

The [residual evaluation](../../src/structure/history.rs) needs both elastic force `K q` and viscous force `C v` on every trial, including the final equilibrium test. The [force routine](../../src/structure/linear.rs) now accumulates these values beside each other at each indirect row index. This keeps the original column order and uses one traversal of the cached nonzero pairs. A near miss still triggers the higher accuracy calculation on the next iterate. Previously, that branch visited the full tangent pattern twice, including reserved entries. It now traverses the compact pairs once, retaining the TwoSum error and the rounding error of each elastic product. On x86-64 with FMA support the existing fused product error can use a hardware instruction. Other hosts use the portable implementation.

The [separate phase experiment](results/forces-phases.json) used three alternating pairs per case with identical timers on both builds. Values are medians in milliseconds per complete motion after gravity. The compensated times are subsets of force time, which is a subset of residual time. Profiling is disabled for all process comparisons.

| Phase | 48-story pulse before | After | 12-story Ridgecrest before | After |
|---|---:|---:|---:|---:|
| All residual work | 273.7 | 142.6 | 579.9 | 331.8 |
| Elastic and viscous products | 225.3 | 96.6 | 431.9 | 189.2 |
| Of which compensated products | 140.0 | 33.2 | 150.4 | 35.7 |

The 48-story case needed compensation on 110 of 391 evaluations. The 12-story case needed it on 814 of 8,200. The product phase fell **57.1% and 56.2%** respectively. An earlier prototype gathered terms by equation. It helped the compensated calculation but slowed ordinary products on the 12-story frame, so we kept column traversal.

### Whole-process changes against the previous release

Medians of three fresh processes per build and backend with the order rotated, in seconds. Positive percentages indicate less elapsed time. These runs use the uninstrumented previous release. Small changes within the observed ranges are inconclusive.

| Case | CPU before | CPU after | CPU saved | CUDA before | CUDA after | CUDA saved |
|---|---:|---:|---:|---:|---:|---:|
| [5-story Ridgecrest](results/forces-recorded.json) | 0.215 | 0.201 | 6.6% | 1.047 | 1.035 | 1.2% |
| [12-story pulses](results/forces-single-long.json) | 1.003 | 0.988 | 1.6% | 0.836 | 0.830 | 0.8% |
| [12-story Ridgecrest](results/forces-recorded-frame.json) | 6.230 | 5.959 | 4.4% | 2.508 | 2.314 | 7.7% |
| [48-story pulse](results/forces-single-wide.json) | 7.438 | 7.497 | −0.8% | 2.185 | 2.005 | 8.2% |

The 48-story CPU median regressed slightly. The ranges overlap at 7.424–7.575 s before and 7.283–7.507 s after. The 48-story and 12-story recorded CUDA runs each improved in all three pairs.

## Concurrent suites

The [concurrent comparison](opensees_suite.py) launches one independent OpenSeesPy process per motion, with the same concurrency as the matching Fast-FEA worker count. Each process constructs a private model. Fast-FEA shares a compiled model, matching gravity state and immutable GPU operators within a process. Both read the inputs, solve every motion and write the requested histories. Suite time is measured from dispatch until the last worker exits, including queueing. Each OpenSees suite was timed **once**. Fast-FEA timings are medians of seven runs. Both suites use synthetic pairs of simultaneous horizontal accelerations, with distinct frequency content across motions.

| Suite | OpenSees Newton | Fast-FEA CUDA | OpenSees / CUDA |
|---|---:|---:|---:|
| [4 motions, 48 stories, 90 steps each](results/forces-wide-comparison.json) | 193.071 s | 1.932 s | 99.9× |
| [11 motions, 12 stories, 270 steps each](results/forces-long-comparison.json) | 74.528 s | 1.020 s | 73.1× |

### Including verification against the saved reference

These Fast-FEA results also include reading back every case and checking it against OpenSees. The first build alternated on successive pairs. Both builds used the same CUDA path. All 210 timed histories matched the previous build on the same backend.

| Workers | Previous checked median (range), s | Updated checked median (range), s | Saved | Faster pairs |
|---|---:|---:|---:|---:|
| [4](results/forces-wide.json) | 2.218 (2.184–2.230) | 2.092 (2.082–2.187) | 5.7% | 7/7 |
| [11](results/forces-long.json) | 1.426 (1.410–1.433) | 1.380 (1.369–1.424) | 3.2% | 7/7 |

In separate profiled replays, median residual time per motion fell from 326.8 to 189.7 ms on the [48-story frame](results/forces-wide-profile.json) and from 110.7 to 73.8 ms on the [12-story frame](results/forces-long-profile.json). Sampled device memory peaks stayed at 422 and 610 MiB respectively. Sampling can miss brief peaks. Worker times overlap.

## What was checked

- The [timing gate](measure.py) checks every sample and signed component of six joint displacement and rotation channels, two absolute acceleration components, story drift and shear, and hinge rotation and moment. The absolute tolerances are 10⁻¹⁰ for displacements, rotations and drift ratios, 10⁻⁸ m/s² for acceleration and 10⁻⁴ N or N·m for shears and moments. Each normalized channel error must also be at most 10⁻⁴. The gate rejects changed time grids, cutbacks, missing channels, nonfinite values, decreasing hinge dissipation and work imbalance above 10⁻⁵ J. GPU runs must use the requested path without a dense retry.
- Eight fresh single-motion OpenSees Newton runs reproduced the canonical archived response hashes. The maximum normalized channel error across the Fast-FEA single-motion comparisons including full Newton was below 1.49 × 10⁻¹¹. The four- and eleven-motion GPU suites stayed below 1.74 × 10⁻¹¹ and 3.70 × 10⁻¹³ respectively. The new OpenSees suites matched the archived response hashes across all 15 motions.
- The [single-motion hashes](results/forces-response-hashes.json) cover 48 timed and 16 separately profiled histories for adaptive modified Newton. For each backend the previous and current builds agreed exactly on the saved history, accepted increments, residuals, correction counts, cutbacks and dynamic factor counts. The concurrent replays independently checked case-file bytes and numerical hashes. Different methods and backends are compared by engineering tolerances.
- [Time-step refinement](results/forces-refinement.json) on the five-story record checked both backends at 10, 5, 2.5 and 1.25 ms against independent OpenSees histories on each grid. The largest normalized error was 4.79 × 10⁻¹¹ and maximum work imbalance was below 5.71 × 10⁻⁸ J. This tests numerical agreement on common grids. It leaves [sensitivity to the time step](ACTIVE_ROWS.md#time-step-sensitivity) and physical calibration as separate questions.
- The [Rust tests](../../src/structure/linear.rs) compare both the dispatched and portable compensated routines against independent full-pattern products, including cancellation, product rounding, off-diagonal mass, asymmetric couplings, reserved zeros and a wide dynamic range. The [integration tests](../../tests/structure.rs) exercise the 12-story response with 44 yielded hinges, 42 of which yielded in both directions, simultaneous 48-story motions, cutbacks and restart. The [earlier intermittent CPU rejection](CORRECTIONS.md#cpu-repeatability) remains unexplained. Errors now include the computed row product, right-hand side, row scale and bound. No acceptance test changed.

## Next measurement

The [follow-up study](PIVOTS.md) measures thread use in OpenSees, compares a stronger CPU solver and separates GPU factorization status checks from reduced solve overhead. The measurements below describe the starting point.

On the recorded 12-story motion, the updated CUDA profile spent 637 ms solving and checking corrections, including 234 ms checking the original sparse equations. Early submission took a further 23 ms, factorization took 370 ms and the entire residual took 326 ms. On the single 48-story motion, factorization led at 344 ms. Next, separate pivoted factorization and reduced solves from device synchronization and the original-equation check. Measure both one motion and a concurrent suite. A change that skips the full residual check or loses rejection on an unstable tangent is unacceptable.

## Reproduce

Measured on 18 December 2026 on Linux x86-64 with a Ryzen 7 3700X, GeForce RTX 5060 Ti (16 GB), driver 620.85.02, Rust 1.100.1 and OpenSeesPy 3.8.0.0 (OpenSees 3.8.0) under Python 3.12.12. The solver builds are `69d86de` and `19c5e84`. The measurement scripts are in `d3b9faa`. Each result includes executable hashes or links to its input experiment by hash.

Single-motion timings used CPU 3 for OpenSees and CPU 5 for Fast-FEA on separate L3 caches. Some trials overlapped builds, tests or other single-motion work on separate cores. The suites used the whole machine in separate runs. Clocks, operating system caches and background activity were uncontrolled. The process ratios are exploratory comparisons. They do not satisfy the [partner benchmark protocol](../../docs/seismic/roadmap.md#benchmark-protocol), which requires repeated, verified suite timings against a tuned CPU workflow on partner models.

Follow the [OpenSees setup](README.md#verification-and-timing). Use a fresh output directory and set `OLD` to the CUDA release executable from `69d86de`. Set `LONG` to the 11-motion OpenSees reference for the 12-story three-pulse case. To generate it, run the long throughput command once under the OpenSees environment without `--reference` and use its `reference.json`. The scripts support fresh references and saved trials. Avoid running benchmark processes on the same CPU core.

```sh
unset CUBLAS_WORKSPACE_CONFIG
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo test --workspace --release --locked
cargo test --workspace --release --locked --features cuda
cargo build --release --locked --features cuda
python3 -m unittest discover -s benchmarks/seismic
PY=.venv-seismic/bin/python
WIDE=tests/reference/seismic/frame-48-8.json.gz
RECORD=tests/reference/seismic/frame-12-6-ridgecrest.json.gz

compare_history() {
  name=$1
  count=$2
  shift 2
  taskset -c 5 python3 benchmarks/seismic/scale.py --compare-active --repeat 3 \
    --baseline-binary "$OLD" --out "runs/forces-$name" "$@"
  taskset -c 5 python3 benchmarks/seismic/scale.py --compare-active --repeat 3 \
    --newton full --out "runs/forces-full-$name" "$@"
  taskset -c 3 "$PY" benchmarks/seismic/opensees_compare.py --repeat "$count" \
    --experiment "runs/forces-$name" "runs/forces-full-$name" \
    --out "runs/forces-$name-comparison"
}
compare_history recorded 3 --recorded
compare_history recorded-frame 1 --recorded --stories 12 --bays 6 --reference "$RECORD"
compare_history single-wide 1 --stories 48 --bays 8 --reference "$WIDE"
compare_history single-long 3 --stories 12 --bays 6 --pulses 3 --reference "$LONG"

compare_suite() {
  name=$1
  workers=$2
  shift 2
  python3 benchmarks/seismic/throughput.py --cuda-solver sparse --cuda-only \
    --workers "$workers" --repeat 7 --baseline-binary "$OLD" --out "runs/forces-$name" "$@"
  python3 benchmarks/seismic/suite_profile.py --experiment "runs/forces-$name" \
    --workers "$workers" --baseline-binary "$OLD" --out "runs/forces-$name-profile"
  "$PY" benchmarks/seismic/opensees_suite.py --experiment "runs/forces-$name" \
    --workers "$workers" --out "runs/forces-$name-comparison"
}
compare_suite wide 4 --stories 48 --bays 8 --motions 4 --reference "$WIDE"
compare_suite long 11 --pulses 3 --reference "$LONG"
"$PY" benchmarks/seismic/refine.py --cuda --out runs/forces-refinement
```

To replay an existing OpenSees trial, pass `--reuse` and its trial directory to [the comparison script](opensees_compare.py) with the original experiment and a fresh output path. To reproduce a convergence failure, use `--algorithm ModifiedNewton --max-iterations 30` or `200` in a separate run. A failed analysis exits with a nonzero status and produces no speed ratio.

For the timer-only baseline, apply just the profiling fields and timestamps from `19c5e84` to `69d86de`, retaining the original two separate products on the compensated path. Replay each generated `profile-cuda_sparse.json` three times per binary, alternating the first build. Check the numerical hash against the unprofiled output before summarizing the phase medians.
