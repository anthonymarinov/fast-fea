# Four concurrent histories on the same frame

The [build history](results/parallel-history.svg) and [size sweep](results/frame-scaling.svg) time a complete group of four finished analyses. A consumer choosing how to run a suite can compare the time until the last result is written. The [single-history graph](results/ridgecrest-history.svg) answers a different question about the latency of one analysis.

## Resources and method

The 24 December 2026 measurements used Linux on a Ryzen 7 3700X and a GeForce RTX 5060 Ti. Every job had the same CPU affinity, logical CPUs 0–3 on four distinct physical cores. The CPU and GPU runs used separate process launches.

* OpenSeesPy 3.8.0.0 ran four fresh interpreters concurrently. Each OpenSees 3.8.0 process solved an entire history with Newton, UmfPack, RCM and a 30-iteration limit. We set and checked one thread per process and limited OpenMP, OpenBLAS and MKL to one thread. Each process built its own model and solved gravity.
* Fast-FEA ran one release process with four history workers, modified Newton and an equilibrium relative tolerance of 10⁻¹². The CPU used `elastic_condensed` for the size sweep and the current build. Hybrid CUDA used `sparse` with one GPU. Workers share setup and gravity where possible. Time integration and the full linear residual checks remain on the host.
* The clocks cover process launch, input, model setup, gravity, transient integration, requested output and exit. OpenSees elapsed time spans the first launch through the last exit, including process orchestration. We never sum or divide the four wall times. Initial input generation, independent verification and instrumented profiles are outside the timed region.

This matches the structural problem, requested motion histories and host core budget. Each motion remains a separate solve. No single factorization is distributed across processes. The algorithms, convergence tests, model reuse, output formats and startup costs differ. The elapsed-time ratios include all of these effects. They cannot isolate the benefit of the GPU or predict the performance of another OpenSees configuration.

## Build history

Each point replays the same 12-story, six-by-six-bay frame with 1,848 independent equations and 48 hinges. It runs **four copies** of the two-component CI.CLC record, each with 2,201 steps. The four OpenSees responses have the same digest as the [original single-history reference](results/pivots-recorded-frame.json). These copies measure concurrency and repeatability. They provide one independent ground motion.

The single four-process OpenSees control took **374.295 s**. Its histories used 3.56 CPU cores on average, computed as the sum of history CPU seconds divided by the entire group wall time. The single-analysis control took **309.571 s**, using about one core despite requesting eight threads. The primary graph uses only the four-process control. That dashed line is a reference for every build, with no estimate of run-to-run variability. Other applications were active on the workstation during parts of the study, particularly during the long OpenSees run.

The [history file](results/history.json) holds the original dates, release binary hashes, four-worker replay dates and raw trials. The six archived executables were rerun on 24 December. The first three CPU builds use `condensed`, followed by `elastic_condensed` beginning at **Elastic CPU**. All use the same input and modified Newton. Three fresh launches per backend alternate CPU first, CUDA first, then CPU first. See [build revisions](ROWS.md#reading-the-single-history-graph). For `6db00e4`, the CPU median was **2.387 s** and the hybrid CUDA median was **2.107 s**. The preceding build took 2.460 and 2.115 s. Those small differences between sessions are sensitive to host load.

## Size sweep on `6db00e4`

The frames double in height. The plan stays six bays in each direction. Every model receives the same four distinct synthetic two-component pulses, with 90 steps at 20 ms. Output grows with the number of floors and hinges. The 48-story frame in the main README table has eight bays each way and 12,000 equations. It is a separate workload.

| Stories | Equations | Fast-FEA CPU | Hybrid CUDA | OpenSees CPU |
|---:|---:|---:|---:|---:|
| 3 | 462 | 0.029 | 0.455 | 2.725 |
| 6 | 924 | 0.068 | 0.460 | 7.069 |
| 12 | 1,848 | 0.172 | 0.524 | 16.768 |
| 24 | 3,696 | 0.545 | 0.625 | 35.780 |
| 48 | 7,392 | 1.769 | 1.111 | 75.544 |

All entries are median seconds for three complete groups per solver and size. OpenSees traversed the sizes in ascending, descending and ascending order. The 48-story groups took 75.544, 75.110 and 86.456 seconds, with 3.89, 3.90 and 3.51 average busy cores respectively. We retained the slower run. CPU won through 24 stories and hybrid CUDA won at 48 stories. The precise crossover is unknown. Longer histories can amortize GPU setup at smaller sizes.

## Verification

The [runner](parallel.py) reopens the independent outputs and verifies model, motion and result digests. The first Fast-FEA launch for each build, workload and backend undergoes [signed channel checks](measure.py) against OpenSees when using a local reference. The largest normalized error across the current workloads was below 2.19 × 10⁻¹¹. Absolute tolerances apply at every sample. Each repeat must reproduce its backend's numerical digest, including accepted steps, histories, cutbacks and factor counts. All four recorded copies must also match the corresponding checked single-analysis digest. No timed case required a cutback or dense GPU retry.

The [first groups](results/parallel-controls.json) and [repeat groups](results/parallel-repeats.json) record the method, affinity, individual process times and history hashes. The repeated OpenSees groups must reproduce the same four signed histories. [Verified digests](results/parallel-verified.json) bind the comparison to the checked Fast-FEA inputs, output hashes, errors and original control. A [routine refresh](SETUP.md#refresh-the-readme) rechecks these before updating the [snapshot](results/current.json) and all three graphs. An altered result needs fresh independent verification.

## Reproduce

Build the CUDA release and use the [OpenSees environment](README.md#verification-and-timing). Choose four physical cores using the machine's CPU topology. The original runs used CPUs 0–3. Each directory must be new.

```sh
cargo build --release --locked --features cuda
taskset -c 0-3 .venv-seismic/bin/python benchmarks/seismic/parallel.py \
  --controls runs/parallel-refs
taskset -c 0-3 python3 benchmarks/seismic/parallel.py \
  --out runs/parallel-run --reference runs/parallel-refs --binary target/release/fast-fea
```

Use `--ridge-only` for a build replay and `--cpu-solver condensed` for the original three releases. Without `--reference` the current release must reproduce the archived comparison digests. A fresh control directory supplies new control and repeat summaries. A reference-backed run writes new verification digests beside its results. Keep existing historical controls associated with their original build data. A new control with different timings has a different fingerprint.
