# Smaller nonlinear solves and recorded earthquake checks

The [follow-up study](BLOCKS.md) separates single corrections from influence columns and extends the release checks to 12,000 equations.

On the 48-story frame, reducing the average update from 432 to 152 equations cut checked GPU time by **17.5%** and checked CPU time by **36.5%**. The smaller five-story case ran fastest on CPU. A recorded earthquake now drives that case and a second OpenSees run checks events between output samples. The frame itself is synthetic. These experiments verify the implementations on specific inputs. They cannot establish predictive accuracy for a real building.

## Matched timings

Median wall seconds over three fresh processes per configuration on 18 December 2026. The same [checker](measure.py) verifies every history from both builds. Each row links to individual trials, input and build hashes, profiles and errors. CPU uses `condensed`. GPU uses `--backend cuda` and `linear_solver: sparse`.

| Case | Equations | Steps | Previous CPU | New CPU | Previous GPU | New GPU |
|---|---:|---:|---:|---:|---:|---:|
| [48 stories, 6 bays](results/active-48-6.json) | 7,392 | 90 | 4.208 | 2.672 | 2.127 | 1.755 |
| [12 stories, 8 bays](results/active-12-8-long.json) | 3,000 | 270 | 3.111 | 2.767 | 1.452 | 1.336 |
| [5 stories, China Lake](results/active-recorded.json) | 170 | 2,201 | 0.453 | 0.361 | 1.359 | 1.185 |

The [eleven-motion suite](results/active-suite-long.json) uses a 12-story, 6-bay frame with 1,848 equations. Each synthetic two-component pulse repeats three times without resetting the structure, giving 270 steps per motion. A worker processes one motion at a time. All 264 histories in the table passed, including the earlier build.

| Workers | Previous CPU (s) | New CPU (s) | Previous GPU (s) | New GPU (s) |
|---:|---:|---:|---:|---:|
| 6 | 5.552 | 5.075 | 2.209 | 1.891 |
| 11 | 6.128 | 5.715 | 1.947 | 1.750 |

The fastest tested configurations gave **2.90×** for GPU versus CPU (11 versus 6 workers). At 11 workers the new GPU path saved 10.1% versus the previous GPU build. This remains short of the [pilot target](../../docs/seismic/roadmap.md) of 3× on two representative project models. The two worker counts come from an [earlier sweep](CUDA.md#eleven-motion-suite).

The [single-record](scale.py) and [suite](throughput.py) drivers rotate trial order. Checked time includes startup, model compilation, initialization, gravity, integration, transfers, output, shutdown and Python verification. OpenSees reference generation, extra profile runs and Nsight tracing are separate. Both binaries were CUDA-enabled release builds. The baseline was `cad9a4a` and the measured solver was `96f74d4`. The matched timing scripts are from `c2facd7`. The host was a Ryzen 7 3700X with an RTX 5060 Ti, driver 620.85.02 on Linux x86-64. Caches and clocks were uncontrolled. Three trials on one machine give a local comparison, with limited precision for small differences.

## Why the reduction works

The [update equations](CUDA.md#how-the-update-works) use a fixed anchor `A₀`, a row selection matrix `E` and a sparse tangent difference `B`, so `A = A₀ + E B`. Set `H = solve(A₀, E)` and `y = solve(A₀, b)`. The small solve is `(I + B H) z = B y`. If row `i` of `B` is zero, that equation says exactly `z[i] = 0`. Its column can therefore be omitted from the other equations even when the tangent is nonsymmetric.

- [CPU](../../src/structure/condensed.rs) and [CUDA](../../src/structure/cuda/update.rs) recompute the active indices from the actual assembled differences on every refresh. Even a one-ULP change stays active. They retain pivoting, full-equation residual checks and existing retry rules. Neither Newton tolerances nor the time grid changed.
- CUDA packs the projection into a square matrix of the current order. Its workspace size is queried on order changes. The correction is scattered into zeroed weights for the original influence columns. Storage for the full structural support remains allocated, so the [model size limits](BACKSOLVE.md#limits-and-recovery) are unchanged.
- Both paths evaluate stiffness and damping forces together using a [per-record sparse cache](../../src/structure/linear.rs). It omits only entries where both coefficients vanish and preserves column order. The compensated near-equilibrium path still evaluates separate products. This trades extra host storage for fewer memory passes. On a 64-bit host each retained tuple costs 24 bytes plus the column offsets per worker.
- The [differential tests](../../src/structure/condensed.rs) change the row membership while keeping the count fixed, cross 32, 64 and 128 rows, return to an empty update and compare with fresh sparse LU. A separate test compares the paired force products bit for bit with two independent traversals.

## Where the time went

One Nsight Systems trace per build and case. Values are GPU kernel milliseconds over the complete process, including gravity. The pivot column sums kernels named `getrf_pivot`. The block column covers `frame_rows`, including the application to many influence columns. Kernel totals exclude CPU assembly and host waits.

| Equations and trace | Pivot | Projection | Blocks | All kernels |
|---|---:|---:|---:|---:|
| [7,392 previous](results/active-48-6-baseline.csv) | 274.89 | 117.77 | 163.93 | 623.02 |
| [7,392 new](results/active-48-6-final.csv) | 58.72 | 20.73 | 167.48 | 283.85 |
| [3,000 previous](results/active-12-8-long-baseline.csv) | 75.23 | 24.13 | 72.68 | 205.48 |
| [3,000 new](results/active-12-8-long-final.csv) | 30.10 | 8.36 | 72.85 | 133.58 |

The 48-story GPU profile used 144–165 active rows out of 432, averaging 151.84. Dynamic factor time fell from 551 to 273 ms, even with 177 dynamic refreshes versus 171 before. On 3,000 equations the average was 46.93 of 108 and the dynamic force and equilibrium phase fell from 181 to 126 ms. The recorded case averaged 16.33 of 45. Rounding order can change the number of Newton corrections. All trials passed with modified Newton, `equilibrium_rtol = 1e-12`, no cutbacks and no dense retries.

The next GPU target is the block application, now 59% of kernel time for 7,392 equations. Separate the initial many-column work from the single-vector solves before changing the planner. GPU startup and gravity also matter, particularly on small models. In exploratory runs, [CUDA Graph](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) replay for repeated single-vector block launches showed no consistent wall-time advantage. A one-matrix [batched LU](https://docs.nvidia.com/cuda/archive/12.8.2/cublas/index.html#cublas-t-getrfbatched) and a custom single-warp triangular solve cost more kernel time on the 3,000-equation case. These prototypes were removed.

## Recorded motion and independent checks

The [model](ridgecrest.json) has 74 joints, 105 members, 45 P–Δ columns, 20 bilinear rotational springs, unequal bays, a tall first story, eccentric mass and a heavier fourth floor. [The input](ridgecrest-suite.json) uses two simultaneous horizontal channels from SCSN station CI.CLC, China Lake, G2 Tower Road. The California Geological Survey V1 header identifies the record as `38457487.CI.CLC.--.HN`. The [USGS gmprocess 2.9.1 distribution](https://pypi.org/project/gmprocess/2.9.1/) includes it in the demo for the [July 2019 M7.1 Ridgecrest earthquake](https://earthquake.usgs.gov/earthquakes/eventpage/ci38457511/executive), event `ci38457511`.

Both channels begin at 03:16:08 UTC on 6 July. The [generator](recorded.py) verifies the file digest and metadata. It takes the common 225.00–245.00 s window inclusive, with east (90°) as X and north (360°) as Y. The 2,001 signed samples at 100 Hz are converted from g using 9.80665 m/s². The peaks are 0.344250 g and 0.510799 g. One leading zero establishes the initial condition and 200 appended zero samples allow free vibration. The window and padding are choices for a repeatable regression. The source is an uncorrected accelerogram excerpt, unsuitable as a design record without engineering selection and processing.

[OpenSees 3.8.0](reference.py) builds its own elements and constraints from the SI inputs, using Steel01, PDelta, Newton, UmfPack and average-acceleration Newmark. It never reads fast-fea results. The [offline Rust tests](../../tests/structure.rs) bind the [stored history](../../tests/reference/seismic/ridgecrest.json.gz) to the full input and compare 2,202 reporting times on CPU and sparse CUDA. Checks cover six signed joint coordinates, absolute acceleration, drift, story shear, hinge rotations and moments, first yield, dissipation inferred from the independent force–rotation path, and the last second's drift mean and range. Sixteen hinges yield. The quiet tail can still contain oscillation.

A [second independent run](../../tests/reference/seismic/ridgecrest-events.json) explicitly inserts midpoints and records every 5 ms. The solver accepts two steps per original interval but retains its 10 ms output grid. Seven of twelve signed drift peaks and ten of sixteen yield onsets occur between reports. The test checks their times, peak values, and all twenty final dissipations. The [benchmark gate](measure.py) also rejects mismatched channel sets, incomplete vectors, accepted-step changes, nonfinite values, falling plastic work and imbalance beyond 10⁻⁵ J. The [negative controls](test_measure.py) exercise rejection paths.

## Time-step sensitivity

[Four independent OpenSees comparisons](results/active-refinement.json) use the same piecewise-linear input and 10 ms output times. The table uses absolute peaks at common reporting times, so it isolates changes in the computed responses. The event test above separately checks extrema between reports. Drift is the maximum over the six requested drift pairs. Roof acceleration is at the interior diaphragm master, node 511. Dissipation sums all springs over all accepted increments.

| Integration step | Accepted steps | Y drift (%) | Roof Y (m/s²) | Base X (kN) | Hinge work (kJ) |
|---|---:|---:|---:|---:|---:|
| 10 ms | 2,201 | 0.47116 | 5.3434 | 1,081.14 | 34.511 |
| 5 ms | 4,402 | 0.47227 | 5.4611 | 1,062.84 | 34.786 |
| 2.5 ms | 8,804 | 0.47268 | 5.5095 | 1,056.93 | 34.834 |
| 1.25 ms | 17,608 | 0.47278 | 5.5219 | 1,055.32 | 34.844 |

All eight runs passed the [absolute and normalized signed-channel checks](MEASUREMENTS.md#numerical-evidence-and-limits). Worst normalized error against OpenSees on the same grid was 4.79 × 10⁻¹¹. Yet the 10 ms roof Y peak was **3.23% below** the 1.25 ms result. Halving the step from 2.5 to 1.25 ms changed it by 0.22% relative to the finer result. The finest run is a comparison point. Project use still needs a time-step study for the demands of interest, component calibration and validation against independent physical data.

## Reproduce

Use the [CUDA build](CUDA.md#try-it) and [OpenSees Python environment](README.md#verification-and-timing). The Rust tests and the recorded benchmark use stored data offline. Run the independent refinement with OpenSees installed. Supply a fresh output directory for each invocation.

```sh
cargo test --workspace --release --locked
cargo test --workspace --release --locked --features cuda
python3 -m unittest discover -s benchmarks/seismic
cargo build --release --locked --features cuda
python3 benchmarks/seismic/scale.py --compare-active --recorded --out runs/clc
.venv-seismic/bin/python benchmarks/seismic/refine.py --cuda --out runs/clc-refinement
```

For matched trials, set `OLD` to the absolute path of the CUDA release executable built at `cad9a4a` in a separate checkout. Omit `--baseline-binary "$OLD"` for current-only runs. The commands generate new OpenSees references unless supplied an exact match with `--reference` for the synthetic cases.

```sh
compare_record() {
  name=$1
  shift
  .venv-seismic/bin/python benchmarks/seismic/scale.py --compare-active \
    --baseline-binary "$OLD" --repeat 3 --out "runs/active-$name" "$@"
}
compare_record 48-6 --stories 48 --bays 6
compare_record 12-8-long --stories 12 --bays 8 --pulses 3
compare_record recorded --recorded
.venv-seismic/bin/python benchmarks/seismic/throughput.py --cuda-solver sparse \
  --baseline-binary "$OLD" --pulses 3 --workers 6 11 --repeat 3 --out runs/active-suite
```

For Nsight, run each binary with `--analysis structure --backend cuda`, the generated `model.json` and `profile-cuda_sparse.json` as its suite under `nsys profile --trace=cuda --sample=none --cpuctxsw=none`. Export `nsys stats --report cuda_gpu_kern_sum --format csv`. NVIDIA Compute Sanitizer memcheck and synccheck reported zero errors in the `frame_` kernels on a 1,848-equation sparse replay.

To regenerate the independent fixtures, omit `--source` to reuse the bundled SI inputs. Supplying it rewrites both inputs from the pinned file. Compare the regenerated JSON content before replacing references. Different gzip or zlib versions may encode identical content differently.

```sh
mkdir -p runs/record-source
.venv-seismic/bin/python -m pip download --no-deps --only-binary=:all: \
  gmprocess==2.9.1 -d runs/record-source
unzip -p runs/record-source/gmprocess-2.9.1-*.whl \
  gmprocess/data/demo/ci38457511/raw/CICLC.v1 > runs/record-source/CICLC.v1
.venv-seismic/bin/python benchmarks/seismic/recorded.py \
  --source runs/record-source/CICLC.v1 --out runs/record-source/ridgecrest.json.gz \
  --events runs/record-source/ridgecrest-events.json
```

The wheel SHA-256 was `ce0bbc19ca5d6bad01f017ed1ebf888e21b208f6e6228cc2f02efac4527e2d43`. The extracted file SHA-256 was `ca29380a432a15142814322eec1a0bf199b15016a0e98548bdfcbba4ed9c0079`.
