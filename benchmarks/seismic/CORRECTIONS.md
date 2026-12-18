# Newton corrections in nonlinear frame histories

In a profiled replay, submitting, solving and checking Newton corrections took **24.2% less time on the 48-story frame** and **19.2% less on the 12-story frame**. The corresponding complete checked suites took **2.8% and 1.9% less time** across seven paired trials. The 12-story frame under recorded Ridgecrest excitation saved **5.8%** across three trials. Gravity, tangent assembly, factorization, nonlinear residuals, response recovery and verification of the output all contribute to the wall clock. The distinction matters when estimating the benefit for a longer record.

The frames are synthetic. The recorded excitation exercises the numerical implementation. A project building still requires calibration and independent engineering review.

## Complete GPU suites

The first build to run alternated between successive pairs. Times in seconds include startup, reading and compiling the model, gravity, dynamic response, output, teardown and [checking every motion against OpenSees](measure.py). The reference generation, phase timers, memory polling and profiler were outside these runs. Percentages use the unrounded medians.

| Motions and workers | Frame | Previous median (range) | Updated median (range) | Time saved | Faster pairs |
|---|---|---:|---:|---:|---:|
| [4, 90 steps each](results/corrections-wide.json) | 48 stories, 12,000 equations | 2.304 (2.283–2.327) | 2.239 (2.210–2.333) | 2.8% | 6/7 |
| [11, 270 steps each](results/corrections-long.json) | 12 stories, 1,848 equations | 1.434 (1.416–1.452) | 1.406 (1.387–1.429) | 1.9% | 6/7 |

Trial ranges overlap on both frames. These modest gains are specific to this machine and workload. Both [wide](results/corrections-wide-profile.json) and [long](results/corrections-long-profile.json) profile replays reproduced the timed numerical response hashes. The largest sampled process memory was unchanged at 422 and 610 MiB respectively. Sampling can miss short peaks.

## What changed

For a tangent `A = A₀ + E B`, first solve `A₀ y = b`. Then use the pivoted [row update](CUDA.md#how-the-update-works) to recover the correction for the actual tangent. The elastic matrix `A₀` stays fixed at a given step size within one motion, even when hinges yield or axial forces change.

- **Replay the two triangular passes.** Each [sparse worker](../../src/structure/cuda/blocks.rs) builds a chain of [explicit CUDA graph nodes](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPH.html) with one dependency between consecutive stages. The arguments point to immutable operator data and the worker’s persistent correction and scratch vectors. Each worker owns the graph even when it shares an immutable operator. Gravity, one-band operators and batches of influence columns use direct calls.
- **Submit the elastic solve before tangent assembly.** On a refresh at unchanged step size, the [integrator](../../src/structure/history.rs) has the complete residual load. The GPU can start that solve while the CPU builds the new tangent. The reduced update uses the same stream. Its coefficients, pivot tests and status reads still apply to the new tangent. A pending result can be consumed once for the identical load and device buffer. Replacing the anchor retires the graph and pending work, including on cutback, restart and dense retry.
- **Check the full equations in one pass over the coefficients.** The [checker](../../src/structure/linear.rs) keeps the signed row sum and the sum of absolute products together. Both use the same indirect row index in the original column order. The row tolerance and cancellation allowance are unchanged. Wrong dimensions and overflowing error bounds now fail explicitly. CPU and CUDA use this same check.

A prototype used stream capture. A repeated concurrent test returned `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`, so the shipped implementation constructs nodes directly without entering capture mode. A trial that fetched four sparse terms at a time made the wide correction kernels slower. The shipped GPU kernels and their accumulation order are unchanged.

## Phase measurements

Median host milliseconds per motion after gravity, from a separate replay of each suite. The correction row includes early submission and full-equation verification. The combined row sums assembly, factorization, early submission and solve/check **per motion** before taking the median. This also captures waits that move into factorization. Worker times overlap and cannot be added to recover suite wall time.

| Phase | 48 stories before | After | 12 stories before | After |
|---|---:|---:|---:|---:|
| Nonlinear residual | 326.0 | 339.4 | 101.6 | 106.7 |
| Assembly | 116.1 | 123.4 | 27.0 | 28.8 |
| Factorization | 200.8 | 205.9 | 123.1 | 128.7 |
| Corrections including submission | 401.6 | 304.3 | 199.3 | 161.1 |
| Of which early submission | 0 | 8.8 | 0 | 9.6 |
| Of which linear verification | 139.1 | 118.3 | 65.1 | 51.0 |
| Combined assembly, factorization and corrections | 723.5 | 643.9 | 349.5 | 317.5 |
| Response recovery | 163.9 | 173.8 | 33.5 | 33.4 |

Across the 48-story suite, 672 of 1,292 solves consumed an early result. The 12-story suite used 5,528 of 8,891. The two builds had identical solve counts, cuSOLVER status reads (2,002 and 14,448), and host/device transfer bytes on each suite.

## GPU submissions and transfer waits

The [Nsight Systems traces](block_profile.py) cover one complete motion per frame, including gravity. Each correlation ID groups the device kernels submitted by a single host call. Counting only top-level graph calls would miss the work done by their nodes. The profiler checks both counts and matches the numerical results and solver counters to an independently checked run of the same binary.

| Traced work, milliseconds unless noted | 48 stories before | After | 12 stories before | After |
|---|---:|---:|---:|---:|
| Host submissions for triangular corrections | 23,590 | 2,821 | 11,648 | 1,092 |
| Triangular kernels executed for corrections | 23,590 | 23,590 | 11,648 | 11,648 |
| Triangular kernels run by graphs | 0 | 21,070 | 0 | 11,368 |
| Triangular correction kernels | 120.48 | 118.88 | 29.56 | 28.58 |
| Reduced LU pivot kernel | 55.47 | 55.46 | 29.93 | 29.93 |
| Reduced pivot application and triangular solve kernels | 16.10 | 15.31 | 16.48 | 16.48 |
| Driver kernel and graph launch calls | 78.21 | 18.67 | 44.09 | 13.14 |
| Device-to-host copies, count | 872 | 872 | 2,181 | 2,181 |
| Device-to-host copy activity | 2.62 | 2.65 | 1.02 | 1.02 |
| Host time in device-to-host copy calls | 197.98 | 208.34 | 43.02 | 48.05 |
| Host time in stream synchronization calls | 1.08 | 1.11 | 1.35 | 1.36 |

On the [48-story trace](results/corrections-trace-wide.json), 301 submissions each ran a chain of 70 kernels. The [12-story trace](results/corrections-trace-long.json) replayed 14 kernels 812 times. Gravity stayed on direct launches. The driver launch row includes all direct driver kernel and graph launches in the process. The reduced solve row sums the permutation and triangular solve kernels identified by `laswp` and `trsv`.

The [CUDA transfer rules](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html) allow calls involving pageable host buffers to wait for preceding device work. These host times overlap kernel execution and include profiling overhead. The measured copy activity is small, so treating the entire host call as data transfer time would greatly overstate the benefit of moving fewer bytes.

The [48-story motion](results/corrections-single-wide.json) took 2.320 s before and 2.216 s after on CUDA. The [12-story motion](results/corrections-single-long.json) took 0.931 s before and 0.891 s after on CUDA. These are medians of three checked trials per build outside the profiler.

## Recorded motion on two frames

The [same Ridgecrest east and north channels](ACTIVE_ROWS.md#recorded-motion-and-independent-checks) drive both frames at 10 ms intervals. Each row below gives medians of three fresh checked processes per method. The order rotates each trial.

| Synthetic frame | CPU before | CPU after | CUDA before | CUDA after |
|---|---:|---:|---:|---:|
| [5 stories, 170 equations](results/corrections-recorded.json) | 0.369 s | 0.361 s | 1.190 s | 1.163 s |
| [12 stories, 1,848 equations](results/corrections-recorded-frame.json) | 6.557 s | 6.517 s | 3.053 s | 2.878 s |

The smaller irregular frame has only one dependency band and takes the direct path. CPU wins on that case. On the larger regular frame CUDA saved **5.8%** versus the previous GPU build and ran **2.26×** as fast as the current CPU condensed solver. All three updated GPU runs were faster than their previous-build counterparts on this frame.

The new [12-story reference](../../tests/reference/seismic/frame-12-6-ridgecrest.json.gz) contains the exact input and independent OpenSees 3.8.0 response for a six-by-six-bay steel frame with 685 joints and 1,596 members. The [generator](scale.py) takes the original acceleration pairs, scale factors, time grid and residual window. The new frame supplies its own gravity loads, geometry, damping, observation points and story cuts. Its 48 rotational springs undergo extensive nonlinear cycling. **44 yielded and 42 accumulated plastic rotation in both directions.** The [release test](../../tests/structure.rs) derives those events and plastic work from independent Steel01 deformation and moment histories. It also checks signed displacements, accelerations, drift, shear and the work balance at all 2,202 reporting times.

The CUDA case replayed one 14-stage graph 5,999 times, consuming 3,249 early solves. Including gravity, both builds performed 6,019 solves and 9,287 status reads. In the separate profile, corrections including early submission took 653 ms versus 823 ms previously. The nonlinear residual took 529 ms, factorization 375 ms and response recovery 150 ms. The [follow-up study](FORCES.md) separates elastic and viscous products from other residual work and times the same inputs directly in OpenSees.

A [separate refinement check](results/corrections-refinement.json) used the five-story frame on CPU and CUDA with 10, 5, 2.5 and 1.25 ms internal increments. The largest normalized channel error versus the OpenSees solution on the corresponding grid was 4.79 × 10⁻¹¹. Maximum work imbalance was below 5.71 × 10⁻⁸ J. Agreement on a common grid leaves [time discretization error](ACTIVE_ROWS.md#time-step-sensitivity) as a separate engineering question.

## Verification and excluded results

The reported comparisons cover 258 timed histories, 46 separately profiled histories and four Nsight replays. Every included motion matched its baseline numerical output exactly on the same backend. Repeated runs count separately. The same-backend numerical checks include accepted steps, cutbacks, dynamic refresh counts and the complete saved history. See the [single-motion hashes](results/corrections-response-hashes.json) and the suite profile files above. The largest normalized channel errors in the GPU suites were 1.74 × 10⁻¹¹ and 3.69 × 10⁻¹³. No included motion required a cutback or dense retry.

One earlier four-worker GPU experiment passed the initial numerical gate but later contained an invalid JSON byte in the third updated trial’s fourth motion. At byte 284,632 the file contained `0x18` where a matching repeat had `0x38`. The cause is unknown. We excluded **all seven pairs** from that experiment and reran the entire comparison in a new directory. The replacement passed both the original checks and independent replay.

The [timing tool](throughput.py) now saves SHA-256 digests of the exact case bytes it checked. The [replay tool](suite_profile.py) verifies them before parsing and separately compares numerical content across runs. These checksums were added after the timing runs here. Older summaries still undergo numerical comparison. A separate two-motion replay tests the new file checks.

The final CUDA build passed the concurrent tests in 20 consecutive runs with 16 test threads. Compute Sanitizer reported zero errors in memcheck with stream-ordered race tracking, initcheck and synccheck on concurrent readers, a changed load and step, and failure of a reduced pivot with work already queued.

## CPU repeatability

A separate mixed CPU/GPU trial stopped when the **previous CPU build** rejected equation 5,129 in the first motion of the 48-story suite. The last accepted time was 1.48 s. The check rejected the next 20 ms increment. The incomplete experiment is excluded from performance comparisons. Its [failure manifest and repeat hashes](results/corrections-cpu-rejection.json) are retained.

Six fresh CPU processes each ran four copies of that load with distinct IDs and four workers. Two used the previous binary, two the capture prototype and two the explicit graph build. All 24 results matched the original [CPU response hash](results/shared-wide-profile.json) exactly. The concurrent four-motion regression now runs in CPU-only release builds as well as on CUDA. The cause of the single rejection remains unresolved. Capture the tangent, load, correction and row error bound if it recurs. No tolerance was relaxed.

## Reproduce

Measured on 18 December 2026 on Linux x86-64 with a Ryzen 7 3700X, GeForce RTX 5060 Ti, driver 620.85.02 and OpenSees 3.8.0. Build revisions were `3728b86` and `e41537d`. Clocks and operating system caches were uncontrolled. The executable hashes are in the linked results. The [profile reader](block_profile.py) checks source hashes, response values, graph calls, graph kernel activity and transfer coverage. It requires Nsight Systems with graph-node tracing and CUDA API activity. The suite profiler samples with `nvidia-smi`.

Use a fresh directory for every output and set `OLD` to the CUDA release binary from `3728b86`. For the eleven-motion reference, run the [OpenSees setup](README.md#verification-and-timing) and generate it once by omitting `--reference` on the long throughput command. Set `LONG` below to the resulting `reference.json`. The other timed cases use the checked-in references. To regenerate the new recorded case, run the 12-story recorded command in that same environment without `--reference` and compare the resulting JSON to the decompressed archive.

```sh
unset CUBLAS_WORKSPACE_CONFIG
cargo test --workspace --release --locked
cargo test --workspace --release --locked --features cuda
cargo build --release --locked --features cuda
python3 -m unittest discover -s benchmarks/seismic
WIDE=tests/reference/seismic/frame-48-8.json.gz
RECORD=tests/reference/seismic/frame-12-6-ridgecrest.json.gz

python3 benchmarks/seismic/throughput.py --cuda-solver sparse --cuda-only \
  --stories 48 --bays 8 --motions 4 --workers 4 --repeat 7 \
  --reference "$WIDE" --baseline-binary "$OLD" --out runs/corrections-wide
python3 benchmarks/seismic/throughput.py --cuda-solver sparse --cuda-only \
  --workers 11 --pulses 3 --repeat 7 --reference "$LONG" \
  --baseline-binary "$OLD" --out runs/corrections-long
python3 benchmarks/seismic/suite_profile.py --experiment runs/corrections-wide \
  --workers 4 --baseline-binary "$OLD" --out runs/corrections-wide-profile
python3 benchmarks/seismic/suite_profile.py --experiment runs/corrections-long \
  --workers 11 --baseline-binary "$OLD" --out runs/corrections-long-profile

python3 benchmarks/seismic/scale.py --compare-active --recorded --repeat 3 \
  --baseline-binary "$OLD" --out runs/corrections-recorded
python3 benchmarks/seismic/scale.py --compare-active --recorded --repeat 3 \
  --stories 12 --bays 6 --reference "$RECORD" --baseline-binary "$OLD" \
  --out runs/corrections-recorded-frame
.venv-seismic/bin/python benchmarks/seismic/refine.py --cuda --out runs/corrections-refinement

python3 benchmarks/seismic/scale.py --compare-active --repeat 3 --stories 48 --bays 8 \
  --reference "$WIDE" --baseline-binary "$OLD" --out runs/corrections-single-wide
python3 benchmarks/seismic/scale.py --compare-active --repeat 3 --stories 12 --bays 6 \
  --pulses 3 --reference "$LONG" --baseline-binary "$OLD" --out runs/corrections-single-long
for frame in wide long
do
  python3 benchmarks/seismic/block_profile.py --experiment "runs/corrections-single-$frame" \
    --baseline-binary "$OLD" --out "runs/corrections-trace-$frame"
done
```
