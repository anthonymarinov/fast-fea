# Faster sparse GPU solves for nonlinear frames

The [multi-record study](SHARED.md) follows this experiment with shared device data and overlapping plan construction.

The 12,000-equation frame took **2.495 s** on sparse CUDA, down **19.4%** from 3.095 s. CPU condensation took 7.716 s. The eleven-motion suite took **1.671 s** on the GPU versus **5.618 s** on the CPU at the fastest tested worker count for each. Small frames can still favor CPU by a wide margin.

These are synthetic structures. Agreement with independent OpenSees analyses verifies the selected equations and outputs on these inputs. The [pilot goal](../../docs/seismic/roadmap.md) still requires a tuned comparison and engineering review on two representative project models.

## Checked wall time

Medians in seconds over three fresh processes per cell. Each link contains the individual trials, executable and input hashes, and worst channel errors. The single-motion files also include separate profiles. The last column compares the two CUDA builds at the same worker count.

| Frame and motion | Equations | Steps per motion | Previous CPU | New CPU | Previous CUDA | New CUDA | CUDA time saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| [48 stories, 8 bays](results/blocks-48-8.json) | 12,000 | 90 | 7.764 | 7.716 | 3.095 | 2.495 | 19.4% |
| [48 stories, 6 bays](results/blocks-48-6.json) | 7,392 | 90 | 2.759 | 2.746 | 1.658 | 1.485 | 10.4% |
| [12 stories, 8 bays](results/blocks-12-8-long.json) | 3,000 | 270 | 2.837 | 2.937 | 1.323 | 1.175 | 11.2% |
| [5 stories, China Lake](results/blocks-recorded.json) | 170 | 2,201 | 0.373 | 0.363 | 1.240 | 1.223 | 1.4% |
| [11 motions, 6 workers](results/blocks-suite-long.json) | 1,848 | 270 | 6.232 | 5.618 | 2.125 | 1.910 | 10.1% |
| [11 motions, 11 workers](results/blocks-suite-long.json) | 1,848 | 270 | 6.163 | 6.111 | 1.782 | 1.671 | 6.2% |

The 12-story, 6-bay suite uses eleven distinct paired pulses, each repeated three times without resetting the state. All 264 suite histories passed. The fastest median ratio was **3.36×** for current CUDA with 11 workers versus current CPU with 6. The CPU solver was unchanged and its six-worker medians varied by about 10% between builds. The earlier [active-row run](ACTIVE_ROWS.md#matched-timings) measured 2.90×. Variation in the CPU comparison alone can move the ratio across 3×. Treat small differences, particularly the recorded case, as inconclusive.

The [single-motion](scale.py) and [suite](throughput.py) drivers rotate method order. Times include startup, model compilation, CUDA initialization where applicable, gravity, dynamics, transfers, output, shutdown and [Python verification](measure.py). Reference generation, phase profiling, memory sampling and tracing are separate. Both builds used CUDA-enabled release executables, CPU `condensed` and CUDA `sparse`. Both used modified Newton at `equilibrium_rtol = 1e-12` for dynamics. No trial took a cutback or dense retry.

Measured 18 December 2026 on Linux x86-64, Ryzen 7 3700X, GeForce RTX 5060 Ti, driver 620.85.02. The previous build was `65367ea`, the measured solver was `0a3cd45` and the trace driver was `7d2be5f`. Caches, clock rates and background CPU load were uncontrolled. Reference generation for the wider frame overlapped part of the 7,392-equation comparison. The 12,000-equation comparison was restarted in full after an interrupted profiling run.

## Kernel traces

The [previous profile](ACTIVE_ROWS.md#where-the-time-went) attributed 59% of kernel time on 7,392 equations to applying sparse blocks. There are two uses of the same operation. The solver applies the elastic factor to one load per correction. It also solves for every column of the [influence matrix](CUDA.md#how-the-update-works) together, once during gravity and once at the dynamic step size in these runs. Each cell gives previous → new. Times are summed GPU kernel milliseconds in a separate Nsight Systems 2026.5.2 trace per build. They exclude CPU work, transfers and gaps between launches.

| Equations and trace | Corrections | Correction ms | Influence ms | All block ms | All kernel ms |
|---|---:|---:|---:|---:|---:|
| [12,000](results/blocks-48-8-trace.json) | 335 → 337 | 160.69 → 120.93 | 131.03 → 77.74 | 291.72 → 198.67 | 428.04 → 336.27 |
| [7,392](results/blocks-48-6-trace.json) | 339 → 326 | 96.27 → 65.73 | 71.44 → 39.76 | 167.72 → 105.49 | 284.48 → 216.73 |
| [3,000](results/blocks-12-8-long-trace.json) | 823 → 822 | 64.82 → 48.38 | 8.04 → 4.52 | 72.85 → 52.91 | 133.61 → 113.60 |
| [170](results/blocks-recorded-trace.json) | 6,222 → 6,222 | 38.63 → 20.74 | 0.16 → 0.07 | 38.79 → 20.81 | 197.72 → 179.30 |

Changing floating-point order can change convergence near a stopping threshold. Dividing correction time by actual solves gives **480 → 359 µs** per correction on 12,000 equations and **284 → 202 µs** on 7,392. The wide frame used **100 → 70** launches per application, reducing correction launches from 33,500 to 23,590 despite two additional solves. The two 432-column applications used 200 → 140 launches in total.

The [trace driver](block_profile.py) checks model and executable hashes and requires identical histories, accepted steps, cutbacks and GPU counters to the corresponding checked profile. It recognizes both the earlier one-grid-row-per-column convention and the new multi-column kernels, including a single partial tile. The raw counts separate row products from off-diagonal couplings and retain the other kernels for comparison.

## Changes to the solve

1. **Visit only reachable rows.** The [host planner](../../src/structure/cuda/blocks.rs) keeps AMD ordering. It uses either sparse columns or dense Cholesky panels without relaxed supernodes. A unit load in column `j` of a triangular diagonal block can only propagate to ancestors of `j` in the [elimination tree](https://epubs.siam.org/doi/10.1137/0611010). Dependency levels strictly increase along this path. Precompute the in-band edges once, then follow parents until the path leaves the band. Use the symbolic pattern for parents even when a numerical value cancels to zero.
2. **Balance fill and launch depth.** Group the first 32 dependency levels together and use 192-level bands thereafter. The early branches have more potential for inverse fill. Deeper bands on the tail reduce serial launches. A tree of at most 128 levels stays in one band. If the upper bound of factor entries plus 192 per column exceeds eight million, retain the previous 128-level partition. Panel padding above the factor budget triggers a retry with sparse columns. The [hard storage and recovery limits](BACKSOLVE.md#limits-and-recovery) remain in force.
3. **Skip copies.** For band `g`, subtract contributions of previously solved bands from the pending load, then apply the inverse of the local triangular diagonal block. Traverse the transposes in reverse for the second pass. Only rows with incoming contributions need the first operation. Solved values and pending loads occupy separate buffers, allowing empty stages to disappear. A single-band solve now uses two launches. For background see [Lu, Niu and Liu on blocked sparse triangular solves](https://www.ssslab.cn/assets/papers/2020-lu-sptrsv.pdf).
4. **Reuse coefficients across columns.** A [GPU warp](../../kernels/src/structure.rs) uses one sparse traversal to accumulate up to four independent influence columns. Every lane participates in the reduction. Unused columns in a partial tile never access memory. The single-vector path keeps one accumulator. All arithmetic remains double precision and full-equation checks stay enabled.

An exploratory alternative removed numerical zeros before ordering. On the 7,392-equation dynamic anchor this shortened the dependency tree from 2,490 to 1,418 levels but increased stored operator entries from 1,451,112 to 1,582,298. The shipped planner keeps the symbolic graph and uses 1,378,190 entries on this case. The band and tile widths are hardware-dependent choices.

## Engineering checks

The [archived OpenSees 3.8.0 case](../../tests/reference/seismic/frame-48-8.json.gz) contains the model, motion and independent responses. It has 4,161 joints, 10,800 members including 3,888 P–Δ columns, rigid floors and 192 bilinear rotational springs. The [reference program](reference.py) constructs OpenSees elements from the inputs and solves with full Newton. The [release test](../../tests/structure.rs) compares CPU condensation or sparse CUDA with that history offline. Its 12,000 equations exceed the 4,096-equation dense GPU retry limit.

- Check all 90 accepted increments and 91 reporting times. Compare the signed joint coordinates, absolute accelerations, 49 drift pairs and their peak values and times, 48 story shears, and every hinge moment and rotation. Check the work balance and infer yield onsets and cumulative dissipation from the independent Steel01 paths. **72 hinges yielded and 44 accumulated plastic rotation in both directions.** The largest normalized channel error for the new GPU run was 1.34 × 10⁻¹¹ on a hinge moment.
- The [planner tests](../../src/structure/cuda/blocks.rs) force both Cholesky layouts on a branched matrix with a disconnected equation and reserved zeros. Replay uses a known solution and scratch initialized to NaN. Device tests compare single vectors against fresh sparse LU and batches up to 33 columns against single-vector results, including partial tiles, shrinking batches and invalid sizes. NVIDIA Compute Sanitizer reported zero errors in memcheck, initcheck and synccheck on the batch test's frame kernels.
- The [Ridgecrest refinement rerun](results/blocks-refinement.json) passed on CPU and CUDA at four internal steps from 10 to 1.25 ms. The largest normalized channel error was 4.79 × 10⁻¹¹ and maximum work imbalance was 5.71 × 10⁻⁸ J or less. The [time-step sensitivity](ACTIVE_ROWS.md#time-step-sensitivity) is much larger than the implementation discrepancy. This recorded input drives a synthetic frame. Neither case establishes performance or safety for a project building.

## Remaining costs

For 12,000 equations the stored operator shrank from 3,881,974 to 3,509,940 entries. Explicit allocations fell from 131,954,844 to 127,426,156 bytes. [Process sampling](results/blocks-48-8-memory.json) observed 420 MiB on both builds, including runtime and library allocations. Sampling can miss short peaks. Concurrent device memory remains an open scheduling question.

In the wide-frame phase profile, setup and gravity fell from 1,025 to 800 ms, dynamic factor work from 630 to 348 ms, and checked solves from 331 to 282 ms. The latter includes 104 ms checking the original equations. Dynamic residual work remained about 338 ms. These host timers overlap the work counted by Nsight. The 93 ms block-kernel reduction only explains part of the 599 ms wall-time difference.

Next, split device initialization, host plan construction and uploads within the two setup phases. For suites, measure whether identical workers can safely share read-only device operators and influence columns. The current cache shares host plans only. For long individual records, cross-band contributions are the largest remaining block cost on the wide frame at 72 ms across single corrections. Keep per-step state private and test changed damping, cutbacks and restart before enabling reuse.

## Reproduce

Use a [CUDA release build](CUDA.md#try-it) and fresh output directories. Set `OLD` to the CUDA release executable from `65367ea`. Omit the baseline flag on all commands for current-only results. The wide frame and recorded case work offline with Python's standard library. The other generated cases and independent refinement need the [OpenSees environment](README.md#verification-and-timing).

```sh
cargo test --workspace --release --locked
cargo test --workspace --release --locked --features cuda
cargo build --release --locked --features cuda
python3 -m unittest discover -s benchmarks/seismic

python3 benchmarks/seismic/scale.py --stories 48 --bays 8 --compare-active \
  --reference tests/reference/seismic/frame-48-8.json.gz \
  --baseline-binary "$OLD" --out runs/blocks-48-8
python3 benchmarks/seismic/block_profile.py --experiment runs/blocks-48-8 \
  --baseline-binary "$OLD" --out runs/blocks-48-8-trace
python3 benchmarks/seismic/memory.py --experiment runs/blocks-48-8 \
  --baseline-binary "$OLD" --out runs/blocks-48-8-memory
python3 benchmarks/seismic/scale.py --recorded --compare-active \
  --baseline-binary "$OLD" --out runs/blocks-recorded

.venv-seismic/bin/python benchmarks/seismic/scale.py --stories 48 --bays 6 \
  --compare-active --baseline-binary "$OLD" --out runs/blocks-48-6
.venv-seismic/bin/python benchmarks/seismic/scale.py --stories 12 --bays 8 --pulses 3 \
  --compare-active --baseline-binary "$OLD" --out runs/blocks-12-8-long
.venv-seismic/bin/python benchmarks/seismic/throughput.py --cuda-solver sparse \
  --workers 6 11 --pulses 3 --repeat 3 --baseline-binary "$OLD" --out runs/blocks-suite
.venv-seismic/bin/python benchmarks/seismic/refine.py --cuda --out runs/blocks-refinement
```

The archive now includes [four independently checked motions](SHARED.md#reproduce). The first `scale.py` command selects the matching pulse. To regenerate only this pulse, use the OpenSees environment with a fresh output directory and omit `--reference`. Profiling requires Nsight Systems with CUDA tracing enabled. Memory sampling uses `nvidia-smi`.
