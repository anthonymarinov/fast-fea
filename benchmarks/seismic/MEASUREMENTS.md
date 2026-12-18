# CPU measurements for nonlinear S1

**17 December 2026 · fast-fea 3636a7f · AMD Ryzen 7 3700X · Linux x86-64 · Rust 1.100.1 · Python 3.14.10**

The [three-story frame](s1-nonlinear.json) has 102 independent equations, 1,538 stored matrix entries and 12 yielding springs. The [pulse](s1-nonlinear-suite.json) takes 90 steps. **Numeric factorization was the largest measured solver phase** for every configuration. On this small system, dense pivoted LU with modified Newton gave the shortest checked time. Keep the sparse full-Newton path as the reference while testing larger models.

## Results

All figures are milliseconds. The first two columns of times are single-record medians over five fresh processes. The last column is the median of three complete suites with eight workers. Each suite repeats **the same pulse 11 times** to test scheduling and repeatability. These runs do not establish performance for 11 different earthquakes or a production building.

| CPU configuration | One record through file output | One record with verification | 11 copies with verification |
|---|---:|---:|---:|
| Sparse LU, full Newton | 74.83 | 78.44 | 192.89 |
| Sparse LU, modified Newton | 52.99 | 58.19 | 146.74 |
| Dense LU, full Newton | 27.16 | 30.63 | 92.56 |
| Dense LU, modified Newton | 20.59 | 24.03 | 80.40 |

[Single-record samples and hashes](results/s1-single.json) · [Repeated-suite samples and hashes](results/s1-repeated.json) · [Measurement commands](README.md#verification-and-timing)

Each process starts with a prepared input file and a new output directory. File-output time includes process startup, model compilation, gravity, integration and output. Checked time also includes reading every case and comparing the selected histories against the preloaded [OpenSees 3.8.0 reference](../../tests/reference/seismic/s1-nonlinear.json) in Python. The [runner](measure.py) rotates configuration order. File caches were uncontrolled. Separate profiling runs collect the following phase times for one record.

| CPU configuration | Newton corrections | Numeric factorizations | Factorization (ms) | Solve and residual check (ms) | Force and residual evaluation (ms) |
|---|---:|---:|---:|---:|---:|
| Sparse, full | 232 | 232 | 60.10 | 1.77 | 1.45 |
| Sparse, modified | 247 | 149 | 39.31 | 1.85 | 1.50 |
| Dense, full | 234 | 234 | 15.84 | 1.62 | 1.44 |
| Dense, modified | 246 | 149 | 10.16 | 1.69 | 1.47 |

These dynamic counters exclude gravity. The modified method refreshes the tangent at the start of each attempt, after a hinge tangent changes and when residual reduction stalls. It took additional corrections and fewer factorizations. In the fastest batch, verification accounted for about half the checked wall time. A larger study should time the result pipeline separately.

## Numerical evidence and limits

Every configuration completed the same 90 accepted steps without a cutback. The worst normalized channel error across the four configurations was below 8 × 10⁻¹². The [Rust regression suite](../../tests/structure.rs) also tests first yielding at individual hinges, cumulative dissipation, signed drift peaks and peak times. On the sparse reference path, the first spring yielded at 0.46 s and the second-story center reached a signed X drift ratio of +0.00779856 at 1.08 s.

The runner uses the [roadmap norm](../../docs/seismic/roadmap.md#numerical-checks) per channel with a normalized tolerance of 10⁻⁴. Absolute per-sample tolerances are 10⁻¹⁰ for displacements, rotations and drift ratios, 10⁻⁸ m/s² for acceleration and 10⁻⁴ N or N·m for shears and moments. The norm floors are 10,000 times the corresponding absolute tolerances. Work imbalance must stay within 10⁻⁵ J.

No GPU frame calculation or commercial-software speed comparison is included. Next, vary the number of stories and bays, measure sparse fill and memory, and test realistic record lengths and output volumes. Compare GPU factorization and batched independent records against the fastest verified CPU configuration at each size. Measure the crossover before choosing a default.
