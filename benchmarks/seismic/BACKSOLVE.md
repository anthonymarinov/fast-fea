# Sparse GPU solves for nonlinear frame histories

This page records the initial sparse implementation. Later studies cover [active rows and recorded motion](ACTIVE_ROWS.md) and the [current block algorithm through 12,000 equations](BLOCKS.md).

On a 12-story frame with 3,000 equations and 270 steps, sparse CUDA completed the checked analysis in **1.45 s**. The previous CUDA implementation took **2.06 s** and the current CPU condensed solver took **3.09 s**. The two smaller, shorter cases favored CPU. These are synthetic moment frames with localized hinges and paired pulses. They establish numerical agreement and timing on one workstation. Performance on project models remains unknown.

## Select a solver

Use a [CUDA build](CUDA.md#try-it) and set `"linear_solver": "sparse"` in each history case's `input` with `--backend cuda`. Look for `cuda_sparse` in the case result. Omitting the option preserves the existing CUDA selection. The [solver table](CUDA.md#try-it) lists all choices. For CPU comparisons, select `"condensed"` to reuse a sparse pivoted factor with nonlinear row updates. The default CPU `"sparse"` refactors the whole tangent.

## Checked time per record

Each entry is the median in seconds over three fresh processes. Each row links to all timings, the separate profiles, input and binary hashes, and worst channel errors.

| Stories × bays per direction | Equations | Steps | CPU condensed | Previous GPU condensed | Current GPU condensed | Sparse GPU |
|---|---:|---:|---:|---:|---:|---:|
| [12 × 4](results/backsolve-12-4.json) | 984 | 90 | 0.163 | 0.688 | 0.707 | 0.658 |
| [12 × 6](results/backsolve-12-6.json) | 1,848 | 90 | 0.540 | 0.852 | 0.857 | 0.786 |
| [12 × 8](results/backsolve-12-8-long.json) | 3,000 | 270 | 3.092 | 2.060 | 1.740 | 1.446 |
| [32 × 6](results/backsolve-32-6.json) | 4,928 | 90 | 2.130 | — | — | 1.423 |
| [48 × 6](results/backsolve-48-6.json) | 7,392 | 90 | 4.227 | — | — | 2.107 |

Dashes mark frames above the dense GPU limit. The 270-step history repeats the same pair of accelerations three times without resetting the structure. At 0.02 s per step the two record lengths are 1.8 s and 5.4 s. Bay count, height, update size and duration all affect performance. These timings do not identify a universal CPU/GPU crossover.

The [runner](scale.py) rotates method order and includes executable startup, model compilation, CUDA initialization, gravity, simulation, transfer, output, process teardown and Python verification. OpenSees reference generation and separate profile runs are outside the timer. The same CUDA-enabled executable at `f64d371` ran the current CPU and GPU paths. The previous GPU executable came from `82d8079`. Measurements used Linux x86-64, Ryzen 7 3700X, RTX 5060 Ti, driver 620.85.02 and OpenSees 3.8.0 on 17 December 2026. Driver and filesystem caches were uncontrolled.

## What changed

[The previous GPU trace](results/backsolve-baseline-kernels.csv) showed 274 ms applying pivot swaps and 392 ms in triangular solves out of 1,002 ms of CUDA kernel time on the 270-step history. [Device copies](results/backsolve-baseline-transfers.csv) took 5.8 ms in aggregate. CUDA API calls can wait on outstanding work, so API duration alone is a poor measure of data movement.

- **Dense GPU path.** Compose the ordered pivot swaps once per full LU. Gather each load in that order during staging and use two [cuBLAS triangular solves](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-trsv) on the packed factors.
- **Sparse GPU path.** At step size `h`, form the elastic operator `A₀ = K + (2/h) C + (4/h²) M`, or `K` for gravity. Only this symmetric positive-definite part goes through sparse Cholesky with approximate minimum-degree ordering on CPU. Keep the geometric and hinge corrections in the pivoted [row update](CUDA.md#how-the-update-works), including nonsymmetric terms.
- **Block application.** The [planner](../../src/structure/cuda/blocks.rs) groups the reordered triangular factor by dependency depth in bands of 128 levels. For each group, subtract earlier groups' contributions, then apply the inverse of that group's triangular diagonal block. Reverse the order with transposed operators for the second pass. Preserve all nonzero entries, including fill. Each warp computes one output row. All influence columns run concurrently during setup. For background on blocking triangular solves, see [Lu, Niu and Liu](https://www.ssslab.cn/assets/papers/2020-lu-sptrsv.pdf).
- **Both GPU paths.** Use warp reductions for sparse projection and cuBLAS matrix-vector multiplication for recovery. One worker owns each stream and every device allocation it touches. Multi-record sparse runs share at most two immutable host plans per model, one static and one dynamic. Compare every coefficient before reuse. A cutback or different damping can require a fresh plan. Each worker recomputes its own influence columns and nonlinear factors.
- **Both backends.** Reuse the elastic effective matrix at fixed step size and traverse only nonzero mass entries for inertia and kinetic energy, preserving eccentric couplings. Every correction is still checked on CPU against the original assembled sparse tangent.

## Where time and memory went

Separate dynamic profiles of the 3,000-equation record, in milliseconds, exclude gravity. The linear residual column is a subset of the solve-and-check column.

| Method | Assemble | Factor and update | Solve and check | Of which linear residual | Force and equilibrium |
|---|---:|---:|---:|---:|---:|
| Previous GPU condensed | 58.2 | 232.6 | 804.9 | Unavailable | 173.8 |
| Current GPU condensed | 34.2 | 207.5 | 493.4 | 66.2 | 182.5 |
| Sparse GPU | 32.9 | 239.9 | 197.6 | 76.3 | 182.4 |

The sparse GPU profile performed 825 correction solves including gravity, compared with 824 in the previous GPU profile. The [new kernel trace](results/backsolve-sparse-kernels.csv) totals 207 ms. Reduced pivoted LU took 76 ms across 518 factorizations, block applications took 73 ms across 19,848 launches, and projections took 24 ms. [Copies](results/backsolve-sparse-transfers.csv) took 7.3 ms. The next experiment should target the reduced LU and launch overhead. The 48-story run had 432 changing rows and spent 554 ms in dynamic factorization versus 212 ms solving and checking.

Explicit device buffers on the 3,000-equation profile fell from 75.8 MB to 16.4 MB. **Observed total GPU memory was unchanged from the previous binary.** In a [separate replay](results/backsolve-memory-12-8-long.json), the largest per-process readings were 324 MiB for both the previous solver and sparse CUDA, and 388 MiB for current dense-anchor CUDA. [At 7,392 equations](results/backsolve-memory-48-6.json), sparse CUDA used 70.6 MB of explicit buffers and reached 388 MiB observed. The [sampler](memory.py) queries `nvidia-smi` by PID, sleeping 20 ms between queries, and checks the entire resulting history against the timed experiment's profile. These one-run samples include runtime and library overhead and can miss short peaks. Host plans are outside device memory. Do not size concurrent jobs from explicit buffer counts alone.

## Eleven-motion suites

The [suite runner](throughput.py) generates eleven motions at different frequencies for the 1,848-equation frame. Each pair drives both horizontal axes simultaneously. Each motion starts from its own gravity state. Three fresh processes per worker count include checking all eleven outputs. For sparse CUDA, 20 of 22 plan installations hit the shared cache in every suite.

| Steps per pair | Workers | CPU condensed (s) | GPU condensed (s) | Sparse GPU (s) |
|---|---:|---:|---:|---:|
| 90 | 6 | 2.014 | 1.725 | 1.237 |
| 90 | 11 | 2.223 | 1.605 | 1.173 |
| 270 | 6 | 5.475 | — | 2.185 |
| 270 | 11 | 6.029 | — | 2.027 |

The [sparse trials](results/backsolve-suite.json) and [dense-anchor trials](results/backsolve-condensed-suite.json) each included a CPU control. The table uses CPU medians from the sparse comparison. The [long suite](results/backsolve-suite-long.json) repeats each pair's own pulse three times, without resets, and compares CPU condensation with sparse GPU solves only. Comparing the fastest CPU and GPU medians among these two worker counts gives **1.72×** for the short suite and **2.70×** for the long suite. These are the six- and eleven-worker configurations that did best in the [earlier worker sweep](CUDA.md#eleven-motion-suite). The longer synthetic suite still falls short of the 3× partner pilot target.

## Limits and recovery

- The [large tower extension](TOWER.md) allows up to 131,072 equations on sparse CUDA and CPU condensation, subject to 4,096 changing rows and 134,217,728 influence entries (1 GiB of FP64 per anchor). A batch contains at most 8,388,608 entries. The GPU planner retains its limits of 8 million Cholesky entries and 16 million stored two-way operator entries. It can shorten the groups of dependent rows as fill grows. The 101,150-equation tower fits these limits. Models with different connectivity can exhaust them much sooner.
- A second near miss with the initial-stress iteration or five unsuccessful corrections on any path enables compensated displacement and velocity updates for the rest of the attempt. The force calculation includes low-order terms in both stiffness and damping products. The equilibrium test is unchanged. The solver discards these extra terms at the acceptance, cutback or restart boundary. For more than 16,384 equations the work ledger sums increments with compensation before updating each step total.
- Within the 4,096-equation dense limit a failed linear residual or singular reduced pivot triggers full GPU LU. Above the limit the correction fails and the time-step controller may retry a smaller step. No automatic switch to CPU occurs. Regression tests cover an incomplete row map, an unavailable dense retry followed by another step, different damping, concurrent records and restart during hinge reversal.
- The previous CPU and prototype GPU paths both stalled at gravity equilibrium on the 48-story frame. Cancellation in `K q` left some rows just outside tolerance. After a missed Newton check within 32 times its threshold, the next stiffness product uses compensated summation and recovers product roundoff via fused multiply-add. The acceptance threshold stays unchanged. This applies to all backends.
- The extended suite exposed a separate cancellation problem when many beam ends map to one diaphragm. Before compensated assembly, `pair-01` and `pair-02` exceeded the 0.0001 N shear limit near the end of the third pulse on both CPU and CUDA. Tightening the Newton tolerance from 10⁻¹² to 10⁻¹⁴ did not resolve it. Compensated accumulation of each transformed stiffness and mass coefficient at model compilation brought the motions within the original limits. Across all eleven motions in the [six-worker diagnostic](results/backsolve-shear.json), the largest absolute story shear error fell from 155 to 2.89 µN on CPU and from 154 to 2.50 µN on sparse CUDA.
- All reported trials used modified Newton and `equilibrium_rtol = 1e-12`. They passed every [signed-history, time-grid and work check](MEASUREMENTS.md#numerical-evidence-and-limits) without cutbacks or dense retries. The largest normalized channel error across the single-record trials and profiles was 2.03 × 10⁻¹¹. Floating-point order can change iteration counts. The 270-step profiles required 495 previous GPU, 498 current GPU condensed and 499 sparse GPU dynamic tangent refreshes.
- NVIDIA Compute Sanitizer memcheck found zero errors in the `frame_` kernels on the 1,848-equation sparse case. Correctness on these fixtures establishes no engineering qualification for other models.

## Reproduce

Use the [OpenSees environment](README.md#verification-and-timing) and a new output directory for each run. The commands below use the current build. To include the previous GPU column, add `--baseline-binary /path/to/old/fast-fea` to the single-record commands through 4,096 equations and to their memory replays. The old executable must be the CUDA release build of `82d8079`.

```sh
cargo build --release --locked --features cuda
for size in 12-4 12-6 32-6 48-6; do
  .venv-seismic/bin/python benchmarks/seismic/scale.py \
    --stories "${size%-*}" --bays "${size#*-}" --repeat 3 \
    --compare-sparse-cuda --out "runs/block-$size"
done
.venv-seismic/bin/python benchmarks/seismic/scale.py \
  --stories 12 --bays 8 --pulses 3 --repeat 3 --compare-sparse-cuda \
  --out runs/block-long
.venv-seismic/bin/python benchmarks/seismic/memory.py \
  --experiment runs/block-long --out runs/block-long-memory
.venv-seismic/bin/python benchmarks/seismic/throughput.py \
  --cuda-solver sparse --workers 6 11 --repeat 3 --out runs/block-suite
.venv-seismic/bin/python benchmarks/seismic/throughput.py \
  --cuda-solver condensed --workers 6 11 --repeat 3 \
  --reference runs/block-suite/reference.json --out runs/block-suite-condensed
.venv-seismic/bin/python benchmarks/seismic/throughput.py \
  --cuda-solver sparse --workers 6 11 --repeat 3 --pulses 3 --out runs/block-suite-long
nsys profile --trace=cuda --sample=none --cpuctxsw=none -o runs/blocks \
  target/release/fast-fea --analysis structure --backend cuda \
  --model runs/block-long/model.json --suite runs/block-long/profile-cuda_sparse.json \
  --out runs/block-trace
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum --format csv runs/blocks.nsys-rep
```
