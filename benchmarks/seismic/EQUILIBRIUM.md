# Large-frame Newton equilibrium on CUDA

On the 35-story [Northridge tower](TOWER.md), the same 2,999-step analysis took **122.67 s on hybrid CUDA** and **467.53 s on one CPU core**. That is 3.81× for this model. The earlier CUDA run took 225.19 s. The updated CPU path also benefits from the precision and tangent changes.

| Run through output | CPU, previous → current | Hybrid CUDA, previous → current | OpenSees CPU |
|---|---:|---:|---:|
| Complete tower history | 630.14 → 467.53 s | 225.19 → 122.67 s | No full run |
| Tower, separate 48-step test from rest | 20.57 → 15.64 s | 7.51 → 5.66 s | 662.00 s |
| Four-story frame, 11 complete motions | 6.46 s current | 4.40 s current | 125.46 s |

[Previous measurements](results/tower.json) · [New measurements and checks](results/tower-device.json) · [Paired profiles](results/residual.json)

Each entry is one process wall time including gravity, setup and history output, measured on 24 December 2026 using a Ryzen 7 3700X and GeForce RTX 5060 Ti. The tower used one host core per solver. CPU and GPU jobs overlapped on separate cores, and other work shared the machine. The event suite used four Fast-FEA workers or four OpenSees processes. We reused the original single-threaded OpenSees 3.8.0 Newton histories and timings after checking input and output hashes. The solvers use different algorithms. The table measures workflow time, including those differences. Small timing changes on the rolling Ridgecrest graphs should be treated as run-to-run variation. Those models are below the new threshold.

## Why the tower got faster

In the original build, stiff rows with little external load could lose an important displacement increment to rounding. A small residual then stagnated until the solver activated compensated corrections and full Newton. The full tangent is expensive and can be unnecessary when the direction was sound.

1. On initial-stress dynamic steps above 16,384 equations both backends now retain the low parts of the displacement and velocity updates beginning with the second correction. On a fixed grid, a refreshed initial-stress tangent restores only positions reachable by the compiled geometric and hinge scatter maps.
2. [CUDA trial and equilibrium kernels](../../kernels/src/equilibrium.rs) evaluate P–Δ, bilinear return mapping, stiffness, damping, mass and the scaled residual. Every equation gathers in a fixed order. The kernels use the same bilinear law and error-free increment routine as the CPU. The [worker](../../src/structure/cuda/equilibrium.rs) keeps the iterate and low parts on its stream. Rejected steps discard all trial history.
3. The [integrator](../../src/structure/history.rs) still checks every scaled equation and the host verifies every correction against the original sparse tangent. Gravity, full tangent recovery, final acceptance and reporting stay on the host. The Newton tolerance of 10⁻¹² and the correction limit are unchanged.

The diagnostic used the same tower with a zero start and both components of input indices 431 through 630, inclusive. **This is a separate 200-step excitation from rest.** It yielded 512 hinges. Each build ran three times with profiling enabled, on CPU core 5, in the order previous, current, current, previous, previous, current. The aggregate wall times include startup and output. Timers below are medians of individual stages and overlap where indicated.

| Instrumented metric | Previous | Current |
|---|---:|---:|
| Process wall, median (range) | 19.17 (18.54–19.28) s | 11.65 (11.62–11.69) s |
| Full Newton rescues | 200 | 2 |
| Corrections | 1,395 | 968 |
| Dynamic residual evaluations | 1,595 on CPU | 1,168 on GPU |
| Residual stage | 4.204 s | 1.117 s |
| Tangent assembly | 1.932 s | 0.069 s |
| Factorization | 2.442 s | 2.049 s |
| Solve including original-equation check | 6.442 s | 4.752 s |
| Original-equation check alone | 2.086 s | 1.458 s |
| Uploaded / downloaded | 1.53 / 1.17 GB | 1.81 / 3.55 GB |

These timings combine fewer iterations, earlier precision recovery, less assembly and the CUDA kernels. They cannot isolate a kernel-only speedup. Transfer totals **increased** relative to the old host residual path. The new complete tower run uploaded 22.24 GB and downloaded 52.13 GB across 17,180 dynamic equilibrium evaluations. Next, measure how much of the 4.752 s correction stage can be saved by eliminating the residual round trip and reducing row diagnostics on device while preserving the full linear check.

## Evidence and limits

* The full record yielded all 560 hinges, with 1.416% maximum drift and no cutbacks. CPU took 14,176 corrections, CUDA 14,181. The maximum normalized error across signed channels was 1.16 × 10⁻¹³ against the new CPU solution. The maximum work imbalance on GPU was 1.31 × 10⁻⁷ J, rounded up. [Independent reconstruction](tower_audit.py) checks the hinge law and work, kinetic energy, drift, integrated motion and a shear-balance approximation. See [tolerances and limitations](TOWER.md).
* For the 48-step tower control, the largest normalized discrepancy against OpenSees was below 9.3 × 10⁻¹¹ on both backends. The equivalent maximum over all eleven smaller-frame records was below 2.3 × 10⁻¹¹. There is no extrapolated OpenSees time or response for the full tower.
* All three runs of each build gave identical within-build response hashes. Comparing the updated 200-step histories with the original build gave a maximum normalized error below 2.6 × 10⁻¹³. Original and current trajectories need not be bitwise identical.
* The new residual workspace costs 35,110,752 device bytes per tower worker. With a 2,680 MiB budget, two of four requested workers were admitted. Reversing the four separate 48-step pulses reproduced all serial response hashes. Sampled process memory peaked at 1,494 MiB with two workers. The admission estimate is conservative.
* Solver agreement bounds numerical discrepancies. See [measured shake-table and column response](SHAKE_TABLE.md) for a separate check on physical fidelity. The tower is a surrogate. These timings do not establish the partner pilot target or building safety.

## Reproduce the comparison

Follow [the tower instructions](TOWER.md#reproduce) with a new output tree and the current binary, including the queue and collection steps. Keep a release CUDA executable built from `6c718ca` in a separate checkout. Use the same Rust toolchain and flags for both. With the variables from those instructions, run the following from the repository root.

```bash
taskset -c 5 "$p" "$s/residual_benchmark.py" "$o/giant" /path/to/previous/fast-fea "$bin"
```

The [profile collector](residual_benchmark.py) records the supplied baseline hash and verifies the current binary against the new tower collection. It checks the deck, response hashes, work ledger and every signed channel before saving. A local replay may use a rebuilt baseline. Publication alongside the previous timings requires the archived baseline hash or a separately reviewed baseline study. For publication, review `$o/study.json` and `$o/giant/residual.json` together before copying them to `results/tower-device.json` and `results/residual.json`. Retain the original `results/tower.json`. Run `python3 benchmarks/seismic/refresh.py --write` and the [seismic tests](README.md#verification-and-timing). The rolling charts use the [paired benchmark procedure](SETUP.md#refresh-the-readme).
