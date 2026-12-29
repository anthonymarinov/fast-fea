# One correction per active hinge

The [35-story tower](TOWER.md) with deterioration on all 560 hinges spent 7.37 seconds factoring reduced systems during a 17.31-second hybrid CUDA run. A spring couples two rotations through one relative angle. Using this fact cut median factorization time to 3.71 seconds and median process time to **13.60 seconds**, a 21.5% reduction. This comparison isolates the solver change. Every tower run on this page keeps the original specified spring strengths. The [compression experiment](AXIAL.md) is separate.

## Paired GPU experiment

On 28 December 2026, a Ryzen 7 3700X and GeForce RTX 5060 Ti ran three fresh processes per build on core 5 in the order A B B A A B. A is the previous release at `89669b2` and B is the solver at `743e6b9`. Use the original Northridge samples 431 through 630 inclusive, preceded by zero, **starting from rest**. This is a separate 200-step excitation. The model has 101,150 equations and uses the [frozen experimental deterioration law](CYCLIC.md#tower-integration). Other CPU work was active on the workstation. The ranges show the observed spread over the three runs.

| Instrumented quantity | A | B |
|---|---:|---:|
| Median wall time through output (range), s | 17.31 (17.29–17.34) | 13.60 (13.40–13.60) |
| Residual evaluation, s | 0.922 | 0.920 |
| Tangent assembly, s | 0.143 | 0.153 |
| Factorization, s | 7.370 | 3.714 |
| Solve including original-equation check, s | 4.443 | 4.341 |
| Of which CPU equation check, s | 1.743 | 1.734 |
| Largest reduced system | 1,024 | 512 |
| Sum of reduced system orders | 662,680 | 333,860 |
| Paired / total reduced factorizations | 0 / 977 | 929 / 977 |

Both builds yielded the same 512 hinges at the same instants and used 966 corrections with no cutbacks or full Newton rescues. Numerical response hashes repeated within each build. Changing the order of operations changes rounding across builds. The largest normalized signed history difference was 1.92 × 10⁻¹³ or less. Maximum differences in plastic rotation and dissipation over all springs and samples were below 7.12 × 10⁻¹⁷ radians and 3.61 × 10⁻¹¹ J. The [checks](measure.py) enforce absolute tolerances on individual samples as well as normalized channel errors. An [independent audit](tower_audit.py) reconstructs floor forces, motion, energy and spring response. [All six profiles](results/hinge-profile.json)

## Mechanics and safeguards

For eligible initial-stress iterations the tangent is `A = A0 + Q D Qᵀ`, where `A0` includes the elastic spring stiffness and fixed gravity stress. Each column of `Q` is the difference of two unit vectors, and each entry of diagonal `D` is the current hinge tangent minus its elastic stiffness. Let `y = A0⁻¹ b` and `H = A0⁻¹ Q`. Solve

```text
(I + D Qᵀ H) z = D Qᵀ y
x = y - H z
```

The implementation differences existing influence columns. It never divides by a stiffness change. Unchanged springs contribute no column. [CPU](../../src/structure/condensed.rs) computes the differences directly. [CUDA](../../src/structure/cuda/update.rs) builds the reduced matrix and [expands the opposite correction signs](../../kernels/src/structure.rs) on device, reusing the original influence buffers.

The optimization requires more than 16,384 equations, an elastic anchor (`elastic_condensed` on CPU or `sparse` on CUDA) and `initial_stress`. [Eligibility](../../src/structure/nonlinear.rs) checks that the changed springs have disjoint endpoint pairs with coefficients +1 and −1 in independent coordinates. Shared active endpoints, mixed constraints, gravity and full Newton use the general solver. The [history solver](../../src/structure/history.rs) continues to assemble the original tangent and check every correction against it. No convergence or cutback tolerance changed.

Direct tests compare the CPU and CUDA results to fresh sparse LU for growing, shrinking and empty updates, sizes on either side of the 256-row GPU threshold and a switch to general rows. Compute Sanitizer memcheck, synccheck and initcheck each passed nine GPU regression tests. The next largest measured stage is the solve and its original-equation check. Profile the triangular solves and device transfers separately before changing verification.

## Other checked runs

The [unprofiled tower with deterioration](results/cyclic-pairs.json) took 62.20 s on CPU and 13.75 s on hybrid CUDA at 10 ms. At 5 ms the times were 107.71 s and 20.65 s. Peak drift changed from 0.6350% to 0.6333%, a 0.26% relative change. The same 512 springs yielded. These are single runs.

The [full, bilinear tower](results/tower-pairs.json) took **396.95 s on CPU and 105.45 s on hybrid CUDA**. These launches overlapped on different host cores. At 2,999 steps the worst normalized CPU–CUDA difference was below 1.15 × 10⁻¹³. All 560 hinges yielded and peak drift reached 1.42%. Comparing each backend with its own previous full history gave errors below 1.13 × 10⁻¹³ and identical first yield times. Full Newton can still need 925 reduced equations. The 512-equation maximum above applies only to the paired experiment.

The separate **48-step** tower input yielded 124 hinges. The archived single-threaded OpenSees Newton run took 662.00 s, versus 14.05 s on CPU and 5.74 s on hybrid CUDA. The worst normalized error against OpenSees was below 9.27 × 10⁻¹¹. On **11 complete records of a smaller four-story frame**, the archived four-process OpenSees control took 125.46 s versus 9.93 s and 4.93 s for four Fast-FEA workers. The maximum normalized error was below 2.28 × 10⁻¹¹. OpenSees did not run the full tower record or the experimental deterioration law. These comparisons use different numerical algorithms. They do not measure a hardware-only speedup.

The [rolling benchmarks](results/current.json) showed mixed results on smaller frames. On the 12-story Ridgecrest model the paired-build medians moved from 2.150 to 2.159 s on CPU and 1.920 to 1.905 s on hybrid CUDA. For eleven concurrent synthetic pulse histories the medians increased from 0.692 to 0.711 s on CPU and 0.867 to 0.899 s on hybrid CUDA. Each figure covers five process launches. Those cases use modified Newton, so the new reduction is inactive. No general speedup is claimed.

## Reproduction

Prepare the original tower, controls and full study as in [TOWER.md](TOWER.md) and [RESIDENT.md](RESIDENT.md#reproduction). Use a fresh directory for the cyclic runs. Set `old` and `bin` to saved CUDA release executables built with the same toolchain. The original measurement used core 4 for cyclic CPU runs and core 5 for cyclic CUDA runs.

```bash
python3 benchmarks/seismic/cyclic_tower.py "$q/giant" "$q/damage" "$bin"
taskset -c 5 python3 benchmarks/seismic/hinge_benchmark.py "$q/giant" "$q/damage" "$old" "$bin"
python3 -m unittest discover -s benchmarks/seismic
```

Add `--collect` to either runner to recheck completed output. The [rolling README measurement](refresh.sh) copies both binaries before starting trials so subsequent Cargo builds cannot replace them. Its smaller modified-Newton frames do not exercise the large-frame optimization.
