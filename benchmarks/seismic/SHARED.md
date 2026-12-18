# Reusing GPU setup across earthquake records

The [worker memory study](MEMORY.md) follows this experiment with smaller library workspaces, an optional concurrency limit and faster P–Δ assembly.

On four distinct paired motions on the 48-story frame, median checked GPU time fell **12.6% and 20.8%** in two sets of seven alternating pairs. Sampled process GPU memory fell from **1,318 to 902 MiB**. On eleven longer motions on a smaller frame the median savings were **3.0% and 3.5%**, small relative to run-to-run variation. Sharing helped most when setup accounted for a large part of the run.

These structures and paired pulses are synthetic. The checks establish numerical agreement for the tested models, time steps and outputs. The [pilot target](../../docs/seismic/roadmap.md) still requires two representative project models, appropriate records and engineering review.

## Checked wall time

The first two experiments compare the [previous solver](BLOCKS.md) at `d46d08c` with the solver at `3fc911d`. The results below are median wall seconds per complete suite. The first experiment alternated which GPU executable ran first in each of seven repetitions. Each row links to all individual trials, response errors, work counters and hashes.

| Suite | Workers | Previous CUDA | New CUDA | Time saved | Faster pairs |
|---|---:|---:|---:|---:|---:|
| [4 motions, 12,000 equations, 90 steps](results/shared-wide-pairs.json) | 4 | 3.322 | 2.632 | 20.8% | 7 of 7 |
| [11 motions, 1,848 equations, 270 steps](results/shared-long-pairs.json) | 11 | 1.593 | 1.545 | 3.0% | 6 of 7 |

The second experiment rotated both CPU and GPU releases, with three fresh processes per cell. CPU used `condensed` and GPU used `sparse`. Both can now reuse a matching gravity solution.

| Suite | Workers | Previous CPU | New CPU | Previous CUDA | New CUDA |
|---|---:|---:|---:|---:|---:|
| [4 motions](results/shared-wide.json) | 4 | 12.884 | 12.465 | 3.292 | 2.612 |
| [11 motions](results/shared-long.json) | 6 | 5.116 | 5.128 | 1.730 | 1.638 |
| [11 motions](results/shared-long.json) | 11 | 5.916 | 5.709 | 1.578 | 1.546 |

For the wide frame the median CPU-to-GPU ratio was **4.77×** at four workers. For the smaller frame it was **3.32×** at the fastest tested settings, six CPU workers and eleven CUDA workers. The six-worker CPU time was essentially unchanged. The longer GPU comparison included a 1.996 s outlier on the new build. The difference on that workload is small relative to run-to-run variation.

After adding a poisoned-lock error path, more tests and archive readers, we repeated the alternating GPU comparison with `e8a6c89` against the same baseline. The [wide-frame repeat](results/shared-wide-head.json) fell from 3.566 to 3.118 s, saving **12.6%** with seven of seven pairs faster. The [eleven-motion repeat](results/shared-long-head.json) fell from 1.645 to 1.588 s, saving **3.5%** with four of seven pairs faster. The wide-frame result held across all 14 pairs. The smaller benefit was less consistent.

The [driver](throughput.py) times process startup, model compilation, device initialization, gravity, dynamics, output, shutdown and [signed-history verification](measure.py). Reference generation and the profiled replays are separate. All **732 histories** passed, with no cutbacks or dense retries. This counts 522 histories in the first two experiments and 210 in the repeat. The maximum normalized channel error on the wide frame was 1.74 × 10⁻¹¹. Within each backend the complete numerical outputs matched across builds and repeated trials. Each motion used modified Newton for dynamics and `equilibrium_rtol = 1e-12`.

Measured on 18 December 2026 using Linux x86-64, Ryzen 7 3700X, GeForce RTX 5060 Ti, driver 620.85.02 and OpenSees 3.8.0. All executables were locked CUDA release builds. The experiments ran separately on one workstation. Background CPU work, memory pressure, clocks and caches were uncontrolled.

## Separating saved work from elapsed time

The first implementation shared GPU data and gravity but built both CPU plans on demand. Its [wide-frame median](results/shared-wide-serial-setup.json) was 3.544 s versus 3.379 s for the previous solver, **4.9% slower** in three trials. The [instrumented replay](results/shared-wide-serial-setup-profile.json) showed three workers waiting about 804 ms each for gravity and another 255 ms for the dynamic operator and columns. The builder spent 426 ms constructing the two CPU plans. Concurrent waits overlap in wall time. The [smaller suite](results/shared-long-serial-setup.json) had much less [plan work](results/shared-long-serial-setup-profile.json).

The final algorithm lets a waiting worker prepare a CPU plan while the first worker initializes CUDA and solves gravity. At most two existing workers take this work, first the dynamic matrix and then gravity. They never wait for one another. Preparation failure leaves the ordinary on-demand path responsible for reporting errors. The consumer compares every matrix coefficient again. In the [wide replay](results/shared-wide-profile.json), two workers prepared plans in 302 and 263 ms concurrently. Both matched. The measured setup and gravity phase took about 560 ms versus 934–956 ms in the previous release in the same replay.

| Full replay | Influence solves | All corrections | Host to GPU, MB | Retained buffers, MB | Sampled process, MiB |
|---|---:|---:|---:|---:|---:|
| [4 motions, previous → new](results/shared-wide-profile.json) | 8 → 2 | 1,400 → 1,292 | 710.2 → 414.9 | 509.7 → 92.5 | 1,318 → 902 |
| [11 motions, previous → new](results/shared-long-profile.json) | 22 → 2 | 9,091 → 8,891 | 467.3 → 379.2 | 79.4 → 7.6 | 1,996 → 1,932 |

One record per worker in these replays permits summing the private device buffers and adding published cache storage once. The retained numbers exclude temporary matrix scratch and driver and library allocations. MB uses 10⁶ bytes. The process maximum uses MiB reported by `nvidia-smi` for that PID, polled with a 20 ms pause between queries. Sampling can miss short peaks. The [counter guide](CUDA.md#reading-device-counters) explains why per-record memory cannot be summed for a queue that reuses workers.

## What can be shared

The model and its equation numbering stay fixed for a suite. The [integrator](../../src/structure/history.rs) and [GPU block planner](../../src/structure/cuda/blocks.rs) use separate checks because sharing an initial state and reusing a matrix require different inputs.

| Data | Required match | Lifetime and miss behavior |
|---|---|---|
| Gravity equilibrium | Same compiled model, solver, reduced gravity vector, Rayleigh coefficients and equilibrium tolerance | Copy the first converged state, including the spring history. Changed inputs solve independently. Failed gravity and dense retries never seed this cache. A checkpoint loads its own saved state. |
| Sparse operator | Same model, static or dynamic slot, CUDA context and every coefficient of the elastic matrix | Use one immutable device operator per slot. A different matrix builds a private operator and leaves the original slot intact. A uniform gravity setup can discard the static buffers before dynamics. |
| Influence matrix `H` | Same operator and the same ordered equation IDs selecting columns of the identity | Build lazily on the first nonzero update. A different set of IDs gets private columns even if its length matches. Only the builder needs a matrix-sized temporary. |
| Newton correction | Private to the worker | Each motion advances its own state, changes the active equations, factors its own reduced tangent and checks every solution in the original equations. |

Gravity uses a fixed load ramp, full Newton and the same static correction limit regardless of the requested dynamic strategy. The CPU `condensed` and CUDA `sparse` solvers each support reuse within their own suites. A new time step invalidates the active nonlinear factor. The dynamic elastic matrix is `K + (2/h) C + (4/h²) M`. Reuse compares the actual entries, so damping changes, cutbacks and a later return to the original step are handled without a tolerance or hash approximation.

The [CUDA allocator](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MALLOC__ASYNC.html) requires cross-stream access to occur after allocation and before release. Each producer completes its stream before publishing data under a lock. Readers launch kernels on their own streams. When retiring an operator, each reader synchronizes before its final reference can be released, including on an error path. The cache holds no mutable right-hand sides, pivot arrays, solver handles or trial states. Locks cover construction and lookup. Ordinary Newton iterations do not acquire them.

## Engineering checks

The [OpenSees 3.8.0 archive](../../tests/reference/seismic/frame-48-8.json.gz) retains the original model and pulse response and adds three independent paired frequency variants generated with the [reference solver](reference.py). [Release tests](../../tests/structure.rs) run all four on concurrent CUDA streams above the 4,096-equation dense retry limit. They check 91 reporting times per record, six signed joint coordinates, absolute accelerations, 49 drift pairs and their peaks, 48 story shears, all 192 hinge histories, first yield, plastic work, work balance and the accepted time grid.

| Motion | Yielded hinges | Hinges with plastic flow in both directions |
|---|---:|---:|
| Original pulse | 72 | 44 |
| Pair 01 | 62 | 28 |
| Pair 02 | 66 | 0 |
| Pair 03 | 68 | 24 |

The [CUDA tests](../../src/structure/cuda.rs) race four readers with distinct loads and active sets, release the original builder, and change the selected equations without changing the rank. A [planner test](../../src/structure/cuda/blocks.rs) changes one coefficient by one representable step before consuming a prepared plan. Other comparisons run each motion in a fresh process after varying gravity, damping, tolerance, excitation and subdivisions and after a failed Newton iteration. Existing tests exercise off-grid restart, dense recovery and an unavailable dense retry.

The [Python checks](test_throughput.py) reject missing or repeated work and mismatched result formats. The [profile replay](suite_profile.py) verifies the model, both suite files and executable hashes. It hashes the complete numerical histories, accepted steps, rejected increments and dynamic factorization counts. It excludes timings, worker assignment and cache ownership, which can change from run to run.

## Remaining costs

The wide frame still needed 1,292 independently checked corrections. In the final replay, dynamic residual evaluation took 482–513 ms per worker and checked solves took 371–415 ms. The smaller frame had 8,891 corrections and a much smaller setup cost per step. Compare these costs on longer recorded inputs before investing in more setup work.

Device memory outside the explicitly retained buffers dominates the eleven-worker process. Measure runtime, handle, transient workspace and allocator costs separately at different worker counts. A memory-bounded scheduler should admit work based on process headroom and per-worker requirements. The current free-memory checks cannot reserve space atomically across streams. Mixed damping, dissimilar time grids and cutbacks can also create additional private operators.

## Reproduce

Use a [CUDA release build](CUDA.md#try-it) and fresh directories. Set `OLD` to the absolute path of the CUDA release executable built at `d46d08c`. All four wide-frame responses are available offline. The [OpenSees environment](README.md#verification-and-timing) is needed to generate the smaller eleven-motion suite.

```sh
cargo test --workspace --release --locked
cargo test --workspace --release --locked --features cuda
cargo build --release --locked --features cuda
python3 -m unittest discover -s benchmarks/seismic

REF=tests/reference/seismic/frame-48-8.json.gz
python3 benchmarks/seismic/throughput.py --stories 48 --bays 8 --motions 4 \
  --reference "$REF" --cuda-solver sparse --workers 4 --repeat 3 \
  --baseline-binary "$OLD" --out runs/shared-wide
python3 benchmarks/seismic/throughput.py --stories 48 --bays 8 --motions 4 \
  --reference "$REF" --cuda-solver sparse --workers 4 --repeat 7 --cuda-only \
  --baseline-binary "$OLD" --out runs/shared-wide-pairs
python3 benchmarks/seismic/suite_profile.py --experiment runs/shared-wide --workers 4 \
  --baseline-binary "$OLD" --out runs/shared-wide-profile

.venv-seismic/bin/python benchmarks/seismic/throughput.py --cuda-solver sparse \
  --workers 6 11 --pulses 3 --repeat 3 --baseline-binary "$OLD" --out runs/shared-long
python3 benchmarks/seismic/throughput.py --cuda-solver sparse --workers 11 --pulses 3 \
  --reference runs/shared-long/reference.json --repeat 7 --cuda-only \
  --baseline-binary "$OLD" --out runs/shared-long-pairs
python3 benchmarks/seismic/suite_profile.py --experiment runs/shared-long --workers 11 \
  --baseline-binary "$OLD" --out runs/shared-long-profile
```

The memory replays require `nvidia-smi`. To check stream lifetimes, run the concurrent CUDA unit test under NVIDIA Compute Sanitizer with `--tool memcheck --track-stream-ordered-races all`. The same test also passed `initcheck` and `synccheck`. Use the executable printed by `cargo test --release --locked --features cuda --bin fast-fea --no-run` and the test filter `concurrent_sparse_readers_share_only_completed_device_data`.

To regenerate the wide reference with OpenSees 3.8.0, use the first wide-frame command with the OpenSees Python interpreter, omit `--reference` and choose a fresh directory. Compare all four responses with the archive before accepting any differences. The suite archive uses `gzip -n -9` and keeps the original pulse unchanged. The [single-motion tool](scale.py) accepts either the original single-case format or the matching motion from a suite archive.
