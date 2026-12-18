# GPU memory and throughput across earthquake records

On a GeForce RTX 5060 Ti, the eleven-worker suite used **610 MiB** at its highest sampled point, down from **1,932 MiB**. Four simultaneous motions on the 48-story frame used **422 MiB**, down from **902 MiB**. The largest savings came from smaller library workspaces. Packing the coefficients for geometric stiffness and sharing matching damping data also reduced host work.

The buildings are synthetic. One test uses recorded ground motion. Project calibration, representative building models and engineering review are still required for the [pilot](../../docs/seismic/roadmap.md).

## Checked wall time

Each time includes a fresh process, compilation of the structural model, library initialization, integration, output, teardown and [verification against OpenSees](measure.py). The [suite driver](throughput.py) alternated which executable ran first within seven pairs. The table shows median seconds for each complete suite. Percentages use unrounded medians.

| Sparse CUDA suite | Workers | Previous | Updated | Time saved | Faster pairs |
|---|---:|---:|---:|---:|---:|
| [4 motions, 12,000 equations, 90 steps](results/memory-wide.json) | 4 | 2.626 | 2.299 | 12.5% | 7 of 7 |
| [11 motions, 1,848 equations, 270 steps](results/memory-long.json) | 11 | 1.514 | 1.446 | 4.5% | 7 of 7 |

A handle probe briefly overlapped the first wide-frame pair. A [fresh seven-pair repeat](results/memory-wide-repeat.json) without the probe reduced the median from 2.627 to 2.309 s (**12.1%**). All seven pairs were faster. The other timings and profiles ran separately from the isolated probes.

A [separate comparison](results/memory-wide-mixed.json) rotated both CPU and GPU builds at four workers for three trials each. On the wide frame, median CPU time went from 11.994 to 11.638 s and GPU time from 2.688 to 2.377 s. The updated GPU run was **4.90×** as fast as the updated CPU condensed solver on this workload.

On the [recorded Ridgecrest motion](results/memory-recorded.json) the 170-equation frame took 0.370 s on CPU and 1.155 s on CUDA, versus 0.368 s and 1.185 s previously. These are small changes over three trials. The CPU was faster on this single small record. The [recording and model description](ACTIVE_ROWS.md#recorded-motion-and-independent-checks) covers the two simultaneous horizontal channels, the 2,201 intervals, yielding and residual drift checks.

## Measuring memory

The [previous study](SHARED.md) counted 7.6 MB of retained application buffers on the eleven-worker case. Most of the remaining memory grew with worker count. The [isolated handle probe](handle_memory.py) creates each nonblocking stream and the two library handles separately. It synchronizes between free-memory readings and retains the handles until all workers have been measured. On an idle device the median incremental allocation per handle was as follows.

| Workspace policy | cuSOLVER handle | Direct cuBLAS handle | Both |
|---|---:|---:|---:|
| [Library default](results/memory-handles-library.json) | 96 MiB | 64 MiB | 160 MiB |
| [One 4 MiB block per pool](results/memory-handles-compact.json) | 36 MiB | 4 MiB | 40 MiB |

[cuSOLVER](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdncreate) has a first-stream workspace in addition to the [cuBLAS workspace pool](https://docs.nvidia.com/cuda/cublas/index.html#cublassetworkspace). Pool sizes and effects on arithmetic can depend on GPU architecture and library version. Each solver worker owns its handles and uses one stream per handle. The structural CLI requests `:4096:1` via `CUBLAS_WORKSPACE_CONFIG` at single-threaded startup. It preserves an existing setting. Use `--cuda-library-defaults` with the variable unset to opt out. The smaller `:16:8` and `:1024:2` trial settings changed numerical response hashes on the eleven-motion case. We discarded both. Rerun the regression cases when changing hardware or libraries.

The [profile driver](suite_profile.py) replays a checked experiment separately from the timings. Each entry is the largest process reading from `nvidia-smi`, with a 20 ms pause between queries. Short peaks can be missed. Values include driver, library, temporary and application allocations. One MiB is 1,048,576 bytes.

| Concurrent workers | [11 motions, previous](results/memory-long-profile.json) | 11 motions, updated | [4 motions, previous](results/memory-wide-profile.json) | 4 motions, updated |
|---:|---:|---:|---:|---:|
| 1 | 324 | 204 | 420 | 300 |
| 2 | 486 | 246 | 582 | 342 |
| 4 | 806 | 326 | 902 | 422 |
| 6 | 1,128 | 408 | — | — |
| 8 | 1,450 | 488 | — | — |
| 11 | 1,932 | 610 | — | — |

## Worker admission

Use `--cuda-memory-mib` to set an **estimated solver budget above the primary CUDA context**. Specify `--threads` as the maximum parallelism. Without a budget the CLI keeps the requested worker count up to the number of cases. The default is still one CUDA worker.

The [planner](../../src/structure/cuda/admission.rs) takes the smaller of the requested budget and observed free memory after leaving 64 MiB of headroom. It subtracts the shared allowance once, then admits as many whole workers as fit. A worker owns one workspace, finishes one case before starting the next and releases its workspace on a solver failure. The manifest preserves the original order and records the estimate, request and admitted count. If even one worker cannot fit, planning fails before publishing a run.

- **Shared storage** covers two sparse operators, influence columns and builder scratch. The planner bounds fill by two triangles and the solver's entry limit. A single record uses a private operator.
- **Private storage** includes vectors, graph arrays, pivoted updates, extra space for changes in reduced order, dense recovery through 4,096 equations and private operators for varying steps, damping or cutbacks. It allows square work arrays for LU. At execution the solver still queries the actual workspace size.
- **Library and runtime allowance** uses the measured change in free device memory around a handle pair, with a floor of 40 MiB on compute capability 9 or later and 12 MiB on older devices. An extra 16 MiB per worker allows for modules, stream state, allocation granularity and small buffers.

| Suite | Requested workers | Solver budget (MiB) | Admitted workers | Estimated solver MiB | Sampled process MiB |
|---|---:|---:|---:|---:|---:|
| 11 motions | 11 | 512 | 3 | 417.2 | 286 |
| 11 motions | 11 | 768 | 6 | 750.0 | 408 |
| 4 motions | 4 | 700 | 2 | 650.9 | 342 |

The conservative allowances include contingencies that these runs never used. A budget can reduce throughput by limiting concurrency. This startup decision provides no hard limit on process memory. The handle probe itself uses device memory. Other processes can affect free-memory readings and consume space later. Per-allocation checks remain enabled. Actual exhaustion under live contention and recovery on smaller devices remain open tests.

## Numerical checks

All **326 timed histories** passed the existing OpenSees checks. The [four-motion reference](../../tests/reference/seismic/frame-48-8.json.gz) includes signed joint motion, accelerations, drift, story shear and hinge response. The solver also reports a separate work ledger. The largest normalized channel errors in the paired GPU comparisons were 1.74 × 10⁻¹¹ for the wide frame and 3.69 × 10⁻¹³ for the eleven motions. The wide and eleven-motion replays kept exactly 1,292 and 8,891 correction solves, respectively.

An additional 182 suite histories and four recorded-motion histories were profiled separately. Across all **512 histories**, each motion reproduced its previous numerical output within the same backend, including accepted steps, cutbacks and dynamic factorization counts. Repeated runs and replays count separately. This is a comparison of 16 distinct loading histories on three models. No timed case used a dense retry or cutback. Separate tests exercise retries, rejected iterations and checkpoint recovery.

The [host force cache](../../src/structure/linear.rs) reuses the first Rayleigh coefficient pair for one compiled model. A one-bit change in either coefficient produces private data. [Packed geometric terms](../../src/structure/nonlinear.rs) store the two transverse projections and the axial coupling in contiguous arrays, keeping member order and accumulation order. Tests check a nonsymmetric P–Δ tangent against closed-form columns and finite differences, compare paired forces bit for bit, exercise mixed damping and preserve 39 valid histories when one of 40 queued cases fails.

## Remaining costs

Median phase milliseconds per motion in one [wide replay](results/memory-wide-profile.json) and one [eleven-motion replay](results/memory-long-profile.json). Concurrent phases overlap. The linear verification time is included in solve and check.

| Phase | Wide, previous | Wide, updated | Eleven, previous | Eleven, updated |
|---|---:|---:|---:|---:|
| Residual | 489 | 317 | 134 | 97 |
| Tangent assembly | 232 | 116 | 53 | 27 |
| Factorization | 211 | 196 | 129 | 117 |
| Solve and check | 402 | 389 | 212 | 190 |
| Of which linear verification | 139 | 134 | 69 | 62 |

The largest remaining measured dynamic phase on both suites is solving and checking corrections. Separate time in triangular applications, pivoted reduced solves, synchronization, transfers and the full-equation check. Preserve the existing equilibrium and linear residual tests through any changes.

## Reproduce

Measured on 18 December 2026 with a Ryzen 7 3700X, GeForce RTX 5060 Ti, Linux x86-64, driver 620.85.02 and OpenSees 3.8.0. The two locked CUDA release builds used `979f3cf` and `3732bd6`. The [extended profiler](suite_profile.py) was added at `7f011bb`. Both frame suites use modified Newton for dynamics and `equilibrium_rtol = 1e-12`. Clocks, caches and background load were uncontrolled.

Set `OLD` to the absolute path of a CUDA release executable built at `979f3cf`. Use fresh directories. The wide and recorded references ship with the repository. For the eleven-motion reference, follow the [OpenSees setup](README.md#verification-and-timing). The isolated probe requires an idle GPU and Linux shared libraries for CUDA, cuSOLVER and cuBLAS. Run each probe in its own process and finish both before collecting timings.

```sh
cargo test --workspace --release --locked
cargo test --workspace --release --locked --features cuda
cargo build --release --locked --features cuda
python3 -m unittest discover -s benchmarks/seismic
unset CUBLAS_WORKSPACE_CONFIG
python3 benchmarks/seismic/handle_memory.py
CUBLAS_WORKSPACE_CONFIG=:4096:1 python3 benchmarks/seismic/handle_memory.py

REF=tests/reference/seismic/frame-48-8.json.gz
python3 benchmarks/seismic/throughput.py --cuda-solver sparse --cuda-only \
  --stories 48 --bays 8 --motions 4 --reference "$REF" --workers 4 --repeat 7 \
  --baseline-binary "$OLD" --out runs/memory-wide
python3 benchmarks/seismic/suite_profile.py --experiment runs/memory-wide \
  --workers 4 --sweep 1 2 --budgets-mib 700 --baseline-binary "$OLD" \
  --out runs/memory-wide-profile
python3 benchmarks/seismic/throughput.py --cuda-solver sparse \
  --stories 48 --bays 8 --motions 4 --reference "$REF" --workers 4 --repeat 3 \
  --baseline-binary "$OLD" --out runs/memory-wide-mixed

.venv-seismic/bin/python benchmarks/seismic/throughput.py --cuda-solver sparse \
  --cuda-only --workers 11 --pulses 3 --repeat 7 --baseline-binary "$OLD" \
  --out runs/memory-long
python3 benchmarks/seismic/suite_profile.py --experiment runs/memory-long \
  --workers 11 --sweep 1 2 4 6 8 --budgets-mib 512 768 --baseline-binary "$OLD" \
  --out runs/memory-long-profile
python3 benchmarks/seismic/scale.py --compare-active --recorded --repeat 3 \
  --baseline-binary "$OLD" --out runs/memory-recorded
```

The [stream lifetime checks](SHARED.md#reproduce) also passed under Compute Sanitizer with `CUBLAS_WORKSPACE_CONFIG=:4096:1`. These cover memcheck with stream-ordered race checks, initcheck and synccheck on the concurrent-reader regression.
