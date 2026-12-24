# Faster startup for hybrid earthquake analysis

On the 48-story pulse, the median fell from **1.847 to 1.470 seconds** after overlapping CUDA startup with frame compilation and reusing sparse analysis. On the same 12-story frame, CPU still won on three pulses and CUDA won on the longer Ridgecrest input. These are synthetic steel frames with localized yielding. The two Ridgecrest cases use a recorded earthquake. None is calibrated to a building.

## Paired timings on 23 December 2026

The [study data](results/setup.json) preserve this experiment. The [README](../../README.md#earthquake-benchmarks) shows the latest separate run of the refresh command. Times are seconds from process launch to exit. Every cell uses the median of five unprofiled fresh processes with the order of builds and methods rotated. This includes input, gravity, time integration, response extraction, JSON output and shutdown. The last column is the reduction in hybrid elapsed time relative to the prior hybrid build.

| Motion | Prior CPU | New CPU | Prior CUDA | New CUDA | CUDA time saved |
|---|---:|---:|---:|---:|---:|
| 5 stories, Ridgecrest | 0.152 | 0.152 | 0.938 | 0.819 | 12.6% |
| 12 stories, three pulses | 0.370 | 0.359 | 0.785 | 0.656 | 16.5% |
| 12 stories, Ridgecrest | 2.205 | 2.211 | 2.091 | 1.949 | 6.8% |
| 48 stories, one pulse | 2.390 | 2.294 | 1.847 | 1.470 | 20.4% |
| 4 simultaneous 48-story motions | 3.574 | 3.446 | 1.855 | 1.679 | 9.5% |
| 11 simultaneous 12-story motions | 0.805 | 0.764 | 1.001 | 0.893 | 10.8% |

All five new CUDA times were below all five prior CUDA times for each row. The smaller CPU differences are less clear. Adding independent verification to each trial gives medians of **1.836 s CUDA and 3.623 s CPU** for four motions and **1.242 s CUDA and 1.118 s CPU** for eleven. The four-motion ratio of 1.97× is below the [3× pilot target](../../docs/seismic/roadmap.md#current-priorities), which also requires two representative project models.

A separate five-run refresh on the same day also reduced all six CUDA medians. On 48 stories the median fell from 1.827 to 1.446 s (20.8%). For the 12-story recorded motion it fell from 2.089 to 1.959 s (6.2%), with the two ranges barely overlapping at 1.991 s. The refreshed four-motion suite including verification took 3.603 s on CPU and 1.865 s on CUDA, a ratio of 1.93×. The two experiments are separate samples.

The baseline is `8e28965` and the updated executable is from `8f719b8`. Both are release builds with CUDA enabled, using modified Newton, CPU `elastic_condensed` or CUDA `sparse`. The host runs the integrator, assembly, residual checks and hinge state. One history worker handles each motion. A temporary host thread can overlap device startup with model compilation. The new hybrid process used a median of 1.10 host cores on the single 48-story pulse, including driver work. The CUDA suites shared one GPU across four or eleven workers.

Tests ran on Linux x86-64, Ryzen 7 3700X (8 physical cores, 16 logical CPUs), RTX 5060 Ti 16 GB, driver 620.85.02, Rust 1.100.1. Single motions had CPUs 0–7 available. Suites could use all 16 logical CPUs. Fast-FEA host math library thread limits were one. CUDA used `:4096:1`. The machine was shared, clock rates and filesystem caches were uncontrolled and the driver had already compiled the PTX.

### OpenSees controls

The README reuses the [21 December individual histories](PIVOTS.md#matched-single-motions) and [18 December process groups](FORCES.md#concurrent-suites) on this workstation. OpenSeesPy 3.8.0.0 on Python 3.12.12 ran OpenSees 3.8.0 on CPU, with Newton, UmfPack and RCM. Single motions requested eight threads but consumed about one core. The concurrent controls ran one independent process per motion. Each reference is one measurement except the three-pulse case, which uses three. The implementations differ in tangent refreshes, convergence checks and output handling. The CPU versus CUDA columns within Fast-FEA give a closer estimate of the payoff from selecting a GPU.

We also reran the 12-story three-pulse control three times on CPU 3 with one thread. The [fresh measurements](results/setup-pulse-control.json) have a median of **48.601 s**, 1,051 dynamic iterations and the same numerical response digest as the eight-core control (46.834 s). The README retains the eight-core series for consistency.

## Where time was saved

* The [CUDA context](../../src/structure/cuda.rs) retains its driver and math library handles through process exit. The availability check previously unloaded those libraries before first use. A [temporary thread](../../src/structure/mod.rs) starts the primary context during frame compilation, before worker admission. A restart skips this overlap. If initialization is unavailable the existing case-level error path still runs.
* The [CPU solver](../../src/structure/linear.rs) reuses the symbolic Cholesky analysis from the initial stability check. It discards the perturbed numerical factor and builds the unsymmetric LU ordering only if needed. The [GPU plan builder](../../src/structure/cuda/blocks.rs) shares the block ordering between gravity and dynamic matrices with the same graph. Every changed matrix still gets a numerical factorization and pivot checks.
* In the separate 48-story profile, frame setup took 202.8 ms, including a 172.6 ms context startup that finished before compilation. The worker then spent 10.6 ms in device initialization. Previously, setup and worker initialization ran sequentially for 235.3 and 342.0 ms. Sparse plan construction fell from 373.0 to 328.3 ms. On five stories 169.0 ms of context startup remained exposed. Phase timings from individual profiles can overlap and should not be summed to reconstruct the medians.

### Should workers wait to form LU batches?

For a best-case timing probe we collected equal-order FP64 matrices from different tangent updates. We compared independent cuSOLVER GETRF streams with [cuBLAS getrfBatched](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-getrfbatched). We reset inputs on device, synchronized and checked every status. After four warmups we alternated five samples of 384 groups each for small orders and 128 for orders above 100. Median time per group of eleven 36-row matrices fell from 244.31 to 64.04 µs. For four 144-row matrices the medians were 498.01 and 499.90 µs. This probe omits gathering, scheduling and complete solution checks.

In actual concurrent replays only **88 of 5,558** factors had another stream ready at the same order within ±10 µs in the eleven-motion suite. The four-motion suite had **0 of 711**, even within ±100 µs. These are counts of factors with potential partners, including both sides of a pair. Tracing can change arrival times. We kept independent pivoted LU and simultaneous workers. [Raw timing samples and readiness counts](results/setup-batch.json)

The [trace reader](factor_windows.py) matches each pivot kernel to the last projection on its stream. It checks the matrix grid against the inferred order, counts against solver output and numerical histories against archived responses. The readiness timestamp is the end of the projection. This depends on the observed cuSOLVER kernel layout. To repeat the long trace, use the previous release binary and the input files from the refresh procedure below. For the wide suite use `wide` and four workers.

```sh
D=runs/frame-refresh/suite-long
T=runs/frame-long-trace
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --export=sqlite -o "$T" "$OLD" --analysis structure --backend cuda --threads 11 \
  --model "$D/model.json" --suite "$D/cuda-suite.json" --out "$T"
python3 benchmarks/seismic/factor_windows.py long "$T.sqlite" "$T"
```

## Validation and recovery

The [checks](measure.py) cover all requested signed samples, accepted times, work balance and monotone dissipation. Each backend preserved its own earlier hashes for histories, accepted steps, cutbacks and factor counts across all six workloads. No timed GPU case used a full retry. We also rechecked the four individual motions against the saved independent OpenSees outputs. The largest normalized channel error was 1.34 × 10⁻¹¹. Absolute limits still apply to each sample.

[Time-step refinement](results/setup-refinement.json) on both backends used the five-story Ridgecrest input at 10, 5, 2.5 and 1.25 ms with fixed reporting times. Each run yielded 16 hinges and matched OpenSees on its own grid. The largest normalized error was 4.79 × 10⁻¹¹. Both release suites passed, including the separately invoked million-element test. Compute Sanitizer memcheck, synccheck and initcheck each passed five targeted CUDA tests.

The [older CPU LU failure](CORRECTIONS.md#cpu-repeatability) remains unresolved. [Three four-worker trials](results/setup-lu.json) matched all four archived LU histories each time. A terminal finite linear residual rejection now records the zero-based failed equation, row product, scale, bound, compressed-column matrix, load and correction in `case-NNNN.linear.json`. The failed manifest entry names it in `linear_rejection` or records a write failure in `linear_rejection_error`. The tolerance is unchanged.

## Refresh the README

To check the committed table, graphs and solver fingerprint, run `python3 benchmarks/seismic/refresh.py`. The check needs neither CUDA nor OpenSees. Use `--write` to regenerate the marked README section and its three SVGs from the [current snapshot](results/current.json) and [build history](results/history.json). A change to the frame solver, kernels or tracked build inputs requires new measurements. The Python test suite also detects a stale table or graph without rerunning the solver.

For a measured update on Linux, keep the previous CUDA release binary at a separate path in `OLD`. Both builds must support the two selected solvers. Use the [CUDA build setup](../../README.md#run-a-solve). The eleven-motion reference can be reused across measured builds. Generate it once with the [OpenSees environment](README.md#verification-and-timing) if needed.

```sh
cargo build --release --locked --features cuda
.venv-seismic/bin/python benchmarks/seismic/throughput.py --workers 11 --pulses 3 \
  --cuda-only --cuda-solver sparse --repeat 1 --out runs/pulse-reference
```

From the repository root, supply a new output directory and the actual hardware description. Reuse exactly the same hardware description on each run of the same host. The graphs show the latest host and keep its series separate from other machines. Only the original host shows OpenSees on the graphs. Set `FRAME_LABEL` to an optional short name of up to 12 characters. The default is the first seven characters of the executable hash. A rerun of the latest build on the same hardware replaces its point. A new build appends a point. All sessions retain the same 12-story recorded input. Set `FRAME_CPUS` to a suitable CPU list for single motions if CPUs 0–7 are unavailable. The [four-worker runs](PARALLEL.md#reproduce) use CPUs 0–3 to match the stored controls. The OpenSees columns remain the historical controls on the original Ryzen workstation.

```sh
benchmarks/seismic/refresh.sh "$OLD" runs/pulse-reference/reference.json \
  runs/frame-refresh 'a Ryzen 7 3700X and GeForce RTX 5060 Ti'
python3 benchmarks/seismic/refresh.py
python3 -m unittest discover -s benchmarks/seismic
```

The [runner](refresh.sh) builds with the lockfile, rotates both builds and both methods for five repeats, and profiles single motions separately. It runs three additional launches per backend for the four-copy history and each of the five sizes, reusing the verified response digests. [Publication](refresh.py) checks the source fingerprint, executable hashes, models, input suites, output digests, solver settings, worker counts and timing pairs before publication. Commit the root README, `results/current.json`, `results/history.json`, `results/ridgecrest-history.svg`, `results/parallel-history.svg` and `results/frame-scaling.svg` together. A changed numerical digest requires independent [single-motion](PIVOTS.md#reproduce) and [suite](FORCES.md#reproduce) comparisons and review of the reference data before publication. Do not replace a failed or incomplete motion with a shorter run.

The [tower study](TOWER.md#reproduce) is a dated experiment with separate source records and timings. The README refresh checks and renders its archived results. It does not launch the tower.

The tower solver revision changed the last corrections of two 48-story motions on each of the two plan sizes. For the six-bay sweep we reran [parallel.py](parallel.py) with `--reference` against all locally retained OpenSees outputs. For the eight-bay suite, regenerate [the verified response hashes](results/tower-wide.json) with `python3 benchmarks/seismic/verify_wide.py runs/frame-refresh/suite-wide runs/verified-wide.json`. It checks the model, both decks and the archived OpenSees response digest, then compares all signed channels on CPU and CUDA. Review before replacing the pinned file. Each build's repeats must agree exactly. The previous build can match the pre-tower values in [pivots-suites.json](results/pivots-suites.json). The current build must match the newly verified values.
