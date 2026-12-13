# Nonlinear solid benchmarks

On the RTX 5060 Ti, the 1,053,696-tetrahedron twist took **2.03 seconds end to end**. The eight-core Ryzen took **26.92 seconds** for the same displacement field. CUDA startup accounts for a larger share of wall time on the smaller specimens.

## Process wall time

Measurements were taken on December 12, 2026, local time. Times are seconds per fresh process. Three-run entries give the median with the minimum and maximum in parentheses. All exercised fields passed the accuracy gates. The large twist measures CPU/GPU scaling. The two external solvers each ran once at that size, with a separate eight-thread Rust solution as their field reference.

| Case | Tetrahedra | Total DOFs | Rust, 1 thread | Rust, 8 threads | Rust, CUDA | NGSolve, PCG | CalculiX, iterative |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bonded compression | 131,712 | 73,167 | 1.915 (1.910–1.960) | 0.460 (0.454–0.468) | 0.447 (0.444–0.452) | 7.817 (7.793–7.833) | 3.156 (3.153–3.171) |
| End twist | 196,608 | 107,811 | 4.678 (4.653–4.721) | 1.623 (1.621–1.657) | 0.562 (0.545–0.572) | 13.136 (13.075–13.144) | 10.868 (10.829–10.892) |
| End twist, large mesh | 1,053,696 | 555,579 | — | 26.919 (26.597–27.422) | 2.030 (1.985–2.034) | 85.162 (1 run) | 85.730 (1 run) |

The eight-thread CPU run was 4.17× faster than the one-thread run in compression and 2.88× faster in the 196,608-element twist.

## Setup and solve

These medians use the prototype's internal timers, in seconds. The solve includes all increments, reductions, final field transfer and reaction recovery. Setup includes allocation, plus CUDA context and module initialization on the GPU. Process wall time also includes writing the displacement field and process teardown.

| Case | CPU solve, 8 threads | CUDA setup | CUDA solve | CPU solve / CUDA solve | CPU wall / CUDA wall |
|---|---:|---:|---:|---:|---:|
| Bonded compression | 0.439 | 0.234 | 0.118 | 3.73× | 1.03× |
| End twist | 1.595 | 0.232 | 0.229 | 6.97× | 2.89× |
| End twist, large mesh | 26.798 | 0.231 | 1.628 | 16.46× | 13.26× |

The 0.55-radian twist used 1,933 PCG iterations at 32 cells per side and 3,403 at 56. The computed torque changed from 0.0813068 to 0.0808438, a 0.57% difference relative to the finer mesh.

## Numerical agreement

Relative nodal field error is the Euclidean norm of the displacement difference divided by the norm of the first eight-thread solution on the same mesh. The independent reference solvers also use FP64.

| Quantity | Largest observed discrepancy |
|---|---:|
| Full displacement field, NGSolve | 3.02e-15 relative |
| Full displacement field, CalculiX | 4.12e-07 relative |
| Strain energy integrated from the CalculiX field | 1.15e-08 relative |
| Twist torque integrated from the CalculiX field | 1.49e-07 relative |
| Resultant end force reported by CalculiX | 9.75e-05 relative |
| Full displacement field, CUDA on the million-element mesh | 5.62e-15 relative |

The twist has a relatively small net end force compared with its opposing shear tractions. Its net force shows the largest relative discrepancy. CalculiX uses its own Newton stopping criterion and prints seven significant digits in the exported field.

The independent manufactured-solution test measured displacement L2 errors of 2.28218e-3, 5.70544e-4, and 1.42636e-4 at 4, 8, and 16 cells per side. The corresponding gradient errors were 2.88675e-2, 1.44338e-2, and 7.21688e-3.

## Protocol

- The machine has an AMD Ryzen 7 3700X and an NVIDIA GeForce RTX 5060 Ti with 16 GB. All processes inherited affinity to CPUs 0–7, one hardware thread per physical core. The multithreaded configurations requested eight workers. OpenBLAS used one thread. GPU driver, Rust toolchains and executable SHA-256 are in the raw measurements.
- Both benchmarks use a unit cube, $\mu=1$, $K=4$, two equal displacement increments, identical tetrahedra and identical boundary values. Compression imposes 16% shortening. Twist imposes a final angle of 0.55 radians. Field ordering and element volumes are checked independently.
- NGSolve 6.2.2608 assembles an automatically differentiated energy, using its block Jacobi smoother and CG. Rust and NGSolve target a free-force norm of 1e-11 times $\mu/n$ and a relative preconditioned CG tolerance of 1e-3. On the first 196,608-element twist Rust took 10 Newton corrections and 1,933 CG iterations. NGSolve took 10 corrections and 1,932 CG iterations. CalculiX 2.23 uses C3D4, nonlinear geometry, and its iterative solver with diagonal scaling.
- The timer covers solver process launch through exit, including solver-native input handling and field output. Generated CalculiX decks are prepared before timing. Rust uses implicit connectivity. NGSolve constructs a Netgen mesh within the timed process. Compilation, reference-field parsing and post-run NumPy checks are outside the timer. Each repetition uses a fresh process and the machine's normal OS and driver caches.
- The prototype exploits this mesh's fixed connectivity and uses an analytic material tangent. The comparison measures these specific implementations, discretizations, linear solvers and output paths. General unstructured-mesh performance requires a separate benchmark.

[Raw cross-solver samples](results/iterative.json) · [Million-element CPU and CUDA samples](results/million.json) · [Million-element external references](results/million-references.json) · [Reproduction commands](../README.md#run-the-benchmarks)
