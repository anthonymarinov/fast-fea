# Hybrid CUDA frame solves

**Sparse CUDA is available for larger frames.** See [startup and sparse plan measurements](SETUP.md), [OpenSees CPU use and matched CPU and CUDA results](PIVOTS.md), [direct OpenSees comparisons and force timings](FORCES.md), [Newton correction timings](CORRECTIONS.md), [worker memory and throughput](MEMORY.md), [multi-record setup](SHARED.md), [block timings through 12,000 equations](BLOCKS.md), [recorded earthquake checks](ACTIVE_ROWS.md) and the [sparse solver limits](BACKSOLVE.md#limits-and-recovery). Short records and small systems can favor CPU. The nonlinear state, residual, Newton controller and verification remain on the host. These fixtures have no project calibration.

The [hinge-pair study](PAIRS.md) covers the current large-frame initial-stress path, including fresh sparse LU checks, limitations and measured results.

## Try it

Follow the [CUDA build instructions](../../README.md#run-a-solve) and install the CUDA runtime libraries including [NVIDIA cuSOLVER](https://docs.nvidia.com/cuda/cusolver/index.html) and [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html). Use a fresh output directory.

```sh
cargo build --release --locked --features cuda
target/release/fast-fea --analysis structure --backend cuda \
  --model benchmarks/seismic/s1-nonlinear.json \
  --suite benchmarks/seismic/s1-nonlinear-suite.json --out runs/s1-cuda
```

The manifest identifies `cuda` and `hybrid-cusolver-lu`. Only history cases run on CUDA. Use `linear_solver` in each case's `input` to select the method.

| Setting | CPU | CUDA |
|---|---|---|
| Omitted | Sparse pivoted LU | Condensed where eligible, otherwise dense |
| `sparse` | Sparse pivoted LU | Sparse elastic anchor with GPU block solves and pivoted updates |
| `dense` | Full pivoted LU up to 512 equations | Full pivoted cuSOLVER LU |
| `condensed` | Sparse anchor and dense update | Dense anchor and dense update on GPU |
| `elastic_condensed` | Sparse elastic Cholesky anchor and pivoted dense update | CPU only |

The default CUDA selection and both dense GPU anchor modes support up to 4,096 equations. Set `"linear_solver": "sparse"` explicitly in each history input to use GPU block solves through 131,072 equations, subject to [fill and update limits](BACKSOLVE.md#limits-and-recovery). Both CPU condensation modes support up to 131,072 equations. Each needs at least one changing row and fewer than half the equations potentially affected. The threshold limits storage and does not guarantee speed.

## How the update works

At a fixed time increment and fixed damping, only [hinge and geometric stiffness entries](../../src/structure/nonlinear.rs) can vary between tangent refreshes. The compiled model stores their unique positions, grouped by reduced equation. Changes in axial force make some couplings nonsymmetric.

1. For `condensed`, factor the first tangent `A₀` with partial pivoting. For sparse CUDA and CPU `elastic_condensed`, use the symmetric elastic effective stiffness for `A₀` and include **all** geometric and hinge tangent changes in the update. Let `E` select the changing rows and `B` contain the sparse differences from those rows of `A₀`. The new tangent is `A = A₀ + E B`.
2. On the first nonzero change, solve `A₀ H = E` for all selected columns together. On CUDA, keep `H` and the factors on the device. Each nonzero CUDA refresh uploads the entries of `B` and the indices of its nonzero rows. For this index set `S`, factor only `I + B[S,:] H[:,S]` with partial pivoting. The active set can change at every refresh.
3. For each correction solve `A₀ y = b`, then `(I + B H) z = B y`. Every row outside `S` reads `z[i] = 0`, so solve for the components in `S` and restore zeros elsewhere. Recover `x = y − H z`. Substitution gives `A x = b` without forming a full frame inverse. When the tangent equals the anchor, skip the reduced solve.
4. Check the full original sparse equations on the host. A singular reduced pivot or failed recovery check on CUDA within the 4,096-equation dense limit triggers a full pivoted GPU factorization for the current and remaining refreshes of the record. A failed full solve or unavailable dense retry propagates to the step controller. CUDA errors never switch a record to CPU.

On dynamic sparse anchors with more than one dependency band, each worker builds a CUDA Graph of triangular kernels for its own correction vector. At a refresh with unchanged step size the GPU can solve `A₀ y = b` while the CPU assembles the tangent. Both the updated reduced factorization and the correction use the same stream. Gravity, single-band operators and influence columns use direct launches. Each graph is retired with its anchor.

Gravity, a changed step size including a cutback, a fresh motion and a checkpoint restore all invalidate the active factor. Sparse workers in a multi-record suite can share an immutable device operator when every elastic coefficient matches. Reusing its influence columns also requires the same ordered equation IDs. See [what can be shared](SHARED.md#what-can-be-shared) for the gravity and synchronization rules. Each suite worker keeps one stream, cuSOLVER handle and compatible allocations between successful records. A failed analysis drops its workspace. The default is one CUDA worker.

## GPU memory and concurrency

Use `--threads N` to run up to N motions concurrently. Set `--cuda-memory-mib M` to reduce that count according to the [solver memory estimate](MEMORY.md#worker-admission). For example, use `--threads 11 --cuda-memory-mib 768` with an eleven-motion suite. The budget is in MiB **above the CUDA context**. It controls admission at startup. Other GPU users, library allocations and allocator behavior can change the actual peak. For a firm process limit leave additional headroom.

The CLI preserves an inherited `CUBLAS_WORKSPACE_CONFIG`. Otherwise, structural CUDA runs set `:4096:1` before initializing threads or CUDA. Pass `--cuda-library-defaults` with that variable unset to restore the previous library policy. CPU and solid analyses reject both CUDA-specific options. The manifest reports the workspace policy in `cuda_workspace`, the admitted count in `workers` and, when budgeting is enabled, the calculation in `cuda_memory`. An estimate too large for even one worker fails before the output directory is created. Every admitted motion keeps its original time step, convergence tests and retry policy.

[GPU wrapper](../../src/structure/cuda.rs) · [Sparse blocks](../../src/structure/cuda/blocks.rs) · [Row updates](../../src/structure/cuda/update.rs) · [Rust PTX kernels](../../kernels/src/structure.rs) · [CPU comparison](../../src/structure/condensed.rs) · [Recovery and isolation tests](../../tests/structure.rs)

## Dynamic equilibrium on large frames

With explicit sparse CUDA and more than 16,384 equations, a worker with a GPU factorization starts each dynamic attempt by uploading its predictor, load and committed hinge states. One kernel computes P–Δ chord forces and hinge trials, including [optional deterioration](CYCLIC.md). A second kernel evaluates each equation in a fixed order, including transformed mass, stiffness, damping and nonlinear corrections. The GPU reduces the residual norm and scaled errors over strided groups of at most 64 rows. Any invalid value takes precedence. The host combines the group maxima, breaking ties by lowest equation index. The full right-hand side still returns for an independent host check of each correction against the original CSC tangent. At fixed step size the sparse graph can read a device copy of the same residual. A final kernel updates the device iterate from the checked solution. Full tangent assembly can request displacement. At convergence the worker downloads state and forces for the work ledger and reporting. Only then can an attempt commit. Rejected attempts restart from the last accepted state.

Gravity and smaller frames keep the host residual. If gravity used a shared state or no correction, the first dynamic attempt may create the worker and use host residuals until the next attempt. The admission estimate includes the record-specific operator, trial data and vectors. Changing records discards this operator even when a worker retains its sparse plans.

For large initial-stress histories both backends retain low-order displacement and velocity increments from the second correction onward. This reduces false stalls from cancellation on stiff rows. The row tolerance, original-system linear check, full tangent rescue and cutback rules stay in effect.

## Reading device counters

- `resident_loads` counts correction graphs supplied from a device residual on the same stream. The first solve at a new step size still takes a host load. These copies stay within device memory and are excluded from host transfer counters.
- `equilibrium_evaluations` counts dynamic residuals assembled on the GPU. For these evaluations the optional `force_s` wall time includes nonlinear trials, row checks and their transfers. `nonlinear_s` counts separately timed host trials only. Use `residual_s` to compare the complete residual stage across releases.

- A history that uses the GPU reports `cuda_sparse`, `cuda_condensed` or `cuda_dense` and a `gpu` object. A completed checkpoint can restore without any device work. Check the counters before counting an analysis as GPU execution.
- Counters cover the current record in this process, including gravity. `factorizations` counts cuSOLVER LU calls. Subtract `reduced_factorizations` to count full factors. `solves` counts full correction solves. `influence_solves` counts multiple-RHS setup calls and `reduced_solves` counts update solves. `full_retry` records the reason for a full-system retry when present. The integrator's `dynamic_factorizations` counts requested tangent refreshes after gravity, including updates with an exactly zero difference.
- `update_rows` and `update_entries` describe the structural support of changes. `reduced_rows_min`, `reduced_rows_max` and `reduced_rows_total` summarize the orders actually factored. Divide the total by `reduced_factorizations` for the mean when the count is positive. All three fields are zero if no update needed a factor. `workspace_reused` indicates buffer reuse from an earlier record. `allocated_bytes` counts private device buffers retained at the end of this record. `cache_bytes_added` counts new device storage published to the model cache by this record. Exclude transient matrix scratch and library and driver allocations from both. Summing private bytes over sequential records counts reused buffers more than once. Transfer bytes include application arrays and status values, excluding internal library traffic.
- `status_reads` and `status_batches` count cuSOLVER status values and the transfers that read them. Each LU, dense influence solve and reduced GETRS solve checks its own status. For at most 256 active rows the projection applies the checked LU pivots directly and cuBLAS solves the two triangles. `reduced_triangular_pairs` counts those reduced solves. They require no GETRS status transfer. Neither counter includes every synchronization. `permutation_builds` counts full LU pivot compositions. `triangular_solves` counts the two full-frame triangular passes per single right-hand side.
- `graph_builds` counts graph builds and `graph_launches` counts submissions of a complete triangular kernel sequence. `early_solves` counts results actually consumed after early submission. Abandoned work still counts toward launches, triangular passes and transfers. `profile.early_launch_s` records host time spent on the early submission. Include it with `solve_check_s` for comparisons. Device work may overlap assembly or finish during factorization.
- `sparse_anchors` counts sparse plan installations and `plan_cache_hits` counts installations from a shared device operator. `influence_cache_hits` counts uses of already computed columns. `block_upload_bytes` is the operator portion of host-to-device transfers. For the last plan, `block_groups` counts dependency bands, `block_entries` counts stored coefficients in both directions and `block_stages` counts nonempty kernel launches per application. Earlier plans may differ. `profile.linear_check_s` is the verification portion of `solve_check_s`. Do not add it a second time.
- When CUDA starts during frame compilation, the manifest records `cuda_context_s` for context initialization and `cuda_context_wait_s` for the remaining wait after compilation. The wait is part of `setup_s`. Do not add the full overlapping context time to setup. The worker's later `profile.cuda_setup.device_init_s` excludes the early initialization. Checkpoint resumes skip the overlap.
- `gravity_reused` in the case result means the integrator copied an already converged static state. With profiling enabled, `gravity_wait_s` and `gravity_plan_s` are portions of `gravity_s`. The latter measures work by a waiting worker on a future plan. `profile.cuda_setup` breaks out host time in initialization, on-demand plan building, uploads, influence generation and cache waits across the record. `prepared_plans` counts exact matches built in advance. These costs are already included in the gravity and factor phases. Asynchronous calls can finish later.

## Earlier dense-anchor results

Measured on 17 December 2026 at `f48b939` using an AMD Ryzen 7 3700X, an RTX 5060 Ti, driver 620.85.02, Linux x86-64 and OpenSees 3.8.0. All methods used one CUDA-enabled binary and modified Newton. Each cell is the median checked wall time in **milliseconds** over three fresh processes. Method order rotates. Time includes process startup and teardown, device initialization, setup, gravity, transfers, output and Python verification. Generating the independent OpenSees histories is outside the timer. Device and filesystem caches were uncontrolled. Each linked file includes individual timings, hashes, errors and a separate profile per method.

| Stories × bays per direction | Equations | Steps | CPU sparse | CPU dense | CPU condensed | CUDA dense | CUDA condensed |
|---|---:|---:|---:|---:|---:|---:|---:|
| [3 × 2](results/condensed-3-2.json) | 102 | 90 | 58.77 | 24.12 | 15.15 | 442.91 | 490.15 |
| [8 × 2](results/condensed-8-2.json) | 272 | 90 | 221.34 | 134.56 | 45.77 | 571.43 | 529.00 |
| [6 × 4](results/condensed-6-4.json) | 492 | 90 | 231.81 | 435.60 | 64.93 | 729.40 | 563.43 |
| [12 × 4](results/condensed-12-4.json) | 984 | 90 | 508.45 | — | 156.33 | 1,512.78 | 684.72 |
| [20 × 4](results/condensed-20-4.json) | 1,640 | 90 | 857.71 | — | 352.85 | 3,540.75 | 873.55 |
| [12 × 6](results/condensed-12-6.json) | 1,848 | 90 | 5,145.65 | — | 542.01 | 4,309.97 | 856.41 |
| [12 × 8](results/condensed-12-8.json) | 3,000 | 90 | — | — | 1,265.27 | — | 1,170.69 |
| [12 × 8](results/condensed-12-8-long.json) | 3,000 | 270 | — | — | 3,115.54 | — | 2,115.70 |

The 90-step histories use a 1.8 s paired synthetic pulse at 0.02 s intervals. The 270-step history repeats the acceleration three times without resetting displacement, velocity, hinge state or work. The two 3,000-equation runs compare only the matched update methods. Dashes indicate unmeasured cases. Changing the bay count changes the sparsity pattern, so these measurements do not establish a general equation-count threshold.

**Where the time went.** In the 984-equation CUDA profiles, the update used 108 rows and 2,922 potentially changing entries. Dynamic factor time fell from 791 to 40 ms and host-to-device traffic fell from 30.02 to 6.59 MB. Solve and residual-check time grew from 74 to 99 ms. Explicit GPU memory grew from 8.01 to 8.99 MB. Full-frame LU still requires quadratic storage.

On the 270-step GPU profile, cuSOLVER performed two full and 513 reduced factorizations. Full and reduced backsolves with host verification took 805 ms after gravity, compared with 233 ms for dynamic factorization. Gravity including setup of the GPU took 491 ms. The [next experiment](BACKSOLVE.md) isolates and reduces that cost.

## Eleven-motion suite

The [suite runner](throughput.py) varies the two pulse frequencies across eleven independent analyses on the 12-story, six-bay frame. Each motion includes gravity and its own material history. All 11 OpenSees references are computed separately. The [initial trials](results/condensed-suite.json) and [additional worker counts](results/condensed-tuning.json) include startup, all outputs, the slowest case, verification, workspace reuse counts and the largest normalized error. Times below are medians over three fresh processes using the same condensed method and the same worker count on each backend.

| Workers | CPU checked seconds | CUDA checked seconds |
|---:|---:|---:|
| 1 | 5.383 | 4.266 |
| 2 | 3.480 | 2.936 |
| 4 | 2.362 | 2.070 |
| 6 | 2.014 | 1.801 |
| 8 | 2.127 | 1.808 |
| 11 | 2.180 | 1.661 |

The fastest tested CUDA run used eleven workers and the fastest CPU run used six. Comparing those medians gives **1.21×** for the complete suite. The roadmap's 3× pilot target remains open. These short synthetic motions share one model. They do not represent the duration, damage distribution or cutbacks of a partner suite.

## Numerical checks

All dense-anchor trials and profiles in this section passed the [existing numerical limits](MEASUREMENTS.md#numerical-evidence-and-limits) at every reporting time. They required no cutbacks or full GPU retries. The largest normalized channel error was below 4 × 10⁻¹². The verifier checks signed displacements, accelerations, drifts, shears, hinge rotations and moments, the time grid and the work ledger. All scaling trials use `equilibrium_rtol = 1e-12`. Different floating-point orders can change the number of Newton corrections and tangent refreshes. For example, the 270-step run used 502 CPU and 495 GPU dynamic refreshes. Compare the per-run counts with the histories.

The regression tests separately exercise a singular update, a residual-triggered full retry, workspace isolation after a failed motion and an off-grid restart during hinge reversal. The restored S1 case reproduced the uninterrupted history and accepted grid exactly on the test GPU. NVIDIA Compute Sanitizer memcheck reported zero errors for the `frame_` kernels on nonlinear S1.

## Reproduce

With the [OpenSees environment](README.md#verification-and-timing) available, run from the repository root. Each command expects a new output directory. Use `--reference <path>/reference.json` to reuse saved reference data for the exact same inputs.

```sh
cargo build --release --locked --features cuda
for size in 3-2 8-2 6-4 12-4 20-4 12-6; do
  .venv-seismic/bin/python benchmarks/seismic/scale.py \
    --stories "${size%-*}" --bays "${size#*-}" --repeat 3 --compare-cuda \
    --out "runs/update-$size"
done
for pulses in 1 3; do
  .venv-seismic/bin/python benchmarks/seismic/scale.py \
    --stories 12 --bays 8 --pulses "$pulses" --repeat 3 --compare-condensed \
    --out "runs/update-12-8-$pulses"
done
.venv-seismic/bin/python benchmarks/seismic/throughput.py \
  --workers 1 2 4 8 --repeat 3 --out runs/update-suite
.venv-seismic/bin/python benchmarks/seismic/throughput.py \
  --workers 6 11 --repeat 3 --reference runs/update-suite/reference.json \
  --out runs/update-tuning
```

## Original dense experiment

The initial cuSOLVER experiment at `7d40053` found no GPU crossover for the four original short records. The archived [102](results/scale-3-2.json), [272](results/scale-8-2.json), [492](results/scale-6-4.json) and [984](results/scale-12-4.json) equation runs preserve the original binary hashes and profiles. See the [sparse experiment](BACKSOLVE.md) for current ratios.
