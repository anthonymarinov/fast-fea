# Reusing the CUDA residual in large sparse solves

The [35-story steel tower](TOWER.md) completed its full 2,999-step Northridge record in **114.70 s on hybrid CUDA** and **434.76 s on one CPU core**. The previous build took 122.67 s and 467.53 s respectively. These single runs occurred in different sessions. Both solvers got faster on this workstation, so the difference between sessions cannot be attributed to the GPU changes alone.

For this study the tower retained all 560 original bilinear hinges. Each backend reproduced its own previous full-history and 48-step response hashes exactly, including accepted steps, cutbacks and dynamic factorization counts. Across backends the worst normalized signed error on the full history was 1.16 × 10⁻¹³. This is an agreement check against the CPU solution. OpenSees checked the two shorter workloads below.

| Workload | CPU (s) | Hybrid CUDA (s) | OpenSees CPU (s) |
|---|---:|---:|---:|
| Tower, full history | 434.76 | 114.70 | No full run |
| Tower, 48 steps around peak acceleration from rest | 15.53 | 6.13 | 662.00 |
| Four stories, 11 earthquakes, 50,943 steps | 6.49 | 4.47 | 125.46 |

Each Fast-FEA timing covers one process through history output on a Ryzen 7 3700X and GeForce RTX 5060 Ti on 25 December 2026. Other jobs shared the machine. The one-worker CPU and hybrid tower runs overlapped on separate cores. The 11-event batch used four workers or four single-threaded OpenSees processes. The [checks](study.py) reused the original hashed OpenSees 3.8.0 Newton outputs and timings. Algorithms differ. The largest signed normalized error against OpenSees over both backends was 9.27 × 10⁻¹¹ on the tower segment and 2.28 × 10⁻¹¹ or less across the 11 records. The [earlier equilibrium study](EQUILIBRIUM.md) measured 5.66 s on the short CUDA tower run. This run was slower. Small-frame changes on the README plots also include scheduling and run-to-run variation.

[Previous study](results/tower-device.json) · [Current study](results/tower-cyclic.json) · [All six profiles](results/cyclic-profile.json)

## Paired measurements

Start from rest, prepend a zero and use samples 431 through 630 inclusive of the same two-component input. This separate 200-step excitation yielded 512 hinges. Both builds made 968 corrections, evaluated all 101,150 equations 1,168 times and invoked two full-Newton rescues. All six numerical response hashes matched. Each process ran on core 5 in the order previous, current, current, previous, previous, current. Timers below are medians per stage. The original equation check is included in the solve timer.

| Instrumented metric | Previous | Current |
|---|---:|---:|
| Process wall, median (range) | 11.74 (11.69–11.78) s | 11.45 (11.43–12.00) s |
| Dynamic residual | 1.088 s | 0.862 s |
| Tangent assembly | 0.067 s | 0.067 s |
| Factorization | 2.084 s | 2.066 s |
| Solve including independent check | 4.644 s | 4.568 s |
| Original sparse equation check on CPU | 1.356 s | 1.372 s |
| Counted host to device | 1.809 GB | 1.027 GB |
| Counted device to host | 3.550 GB | 2.655 GB |
| Correction loads reused on device | 0 | 967 |

The residual stage took 20.8% less time and combined counted traffic fell 31.3%. Median wall time declined 2.5% with overlapping ranges. The counters cover solver transfers, excluding traffic internal to libraries. On the full record, 14,180 of 14,181 dynamic correction loads stayed on the GPU. Counted traffic went from 74.38 GB to 49.74 GB.

## Algorithm and checks

The [residual kernel](../../kernels/src/equilibrium.rs) still evaluates each physical equation in the same FP64 order. A separate kernel scans at most 64 strided rows per lane to preserve adjacent loads. It emits the maximum absolute residual, maximum scaled error and its equation number. Any invalid value outranks every finite value. The [host](../../src/structure/cuda/equilibrium.rs) resolves ties by lowest global equation, even across lanes. Tests inject tied extrema, infinities and nonfinite inertia. The CPU receives the full load and checks every correction with the original sparse matrix.

On a fixed time step, a same-stream device copy feeds the [sparse correction graph](../../src/structure/cuda/blocks.rs). A queued solve binds to one buffer, one operator and one bitwise-identical right-hand side, and can be consumed only once. Changes of step size, gravity, dense recovery and host-owned trials retain the ordinary upload path. The tests exercise restarts, rejected steps, cache changes, a failed reduced pivot and mixed springs. The Newton tolerance and equation checks are unchanged.

The largest remaining stage is solving and checking each correction. Experimental scheduling of small stages and prefetching long rows showed no consistent gain. The committed code preserves the existing sparse accumulation order. The next study should separate triangular solves from the reduced-system work on a model with evolving tangents.

## Reproduction

Use the [tower preparation and controls](TOWER.md) and the [paired replay procedure](EQUILIBRIUM.md). Build the previous release from `9ad3975` and the solver from `5197c13` with the same Rust and CUDA environment. Set `q` to a new study directory and `old` to the saved previous binary. The commands below assume the usual `giant/model.json` and `giant/suite.json` and completed `study.json` in the parent.

```bash
bin=target/release/fast-fea
taskset -c 5 python3 benchmarks/seismic/residual_benchmark.py "$q/giant" "$old" "$bin"
taskset -c 5 python3 benchmarks/seismic/cyclic_tower.py "$q/giant" "$q/damage" "$bin"
```

The first command checks both builds on the original bilinear frame. The second runs the [optional spring experiment](CYCLIC.md) under both backends at 10 and 5 ms. Add `--collect` to the second command to recheck existing outputs. On the measured workstation the 10 ms CPU run used core 4, the 5 ms CPU run used core 7 and both CUDA runs used core 5.

## Small-frame timing check

The four-worker Ridgecrest points in the rolling chart rose to 3.101 s on CPU and 2.601 s on hybrid CUDA. The CPU audit of the tower was sharing core 2 during those trials. We kept those points and [repeated the same four-worker workload](results/cyclic-ridgecrest.json) after the other studies and regression tests finished. All response hashes matched. Each executable ran three CPU and three hybrid CUDA trials on cores 0–3, with the CPU/GPU order reversed on the middle pair.

| Four complete Ridgecrest records | Previous build | Current build |
|---|---:|---:|
| CPU median | 2.442 s | 2.454 s |
| Hybrid CUDA median | 2.073 s | 2.129 s |

The repeat shows a small slowdown on this workload. It has 1,848 equations, below the GPU residual threshold. A single-history comparison within the main benchmark also showed mixed results. The previous CPU and CUDA medians were 2.273 s and 1.976 s. The current medians were 2.211 s and 2.011 s. Avoid extrapolating tower gains to small models.

To run the additional check, add `--ridge-only` to [parallel.py](parallel.py) with `taskset -c 0-3`, a fresh output directory per executable and the same solver options as the main benchmark. This uses the verified four-process OpenSees reference from the [parallel study](PARALLEL.md).
