# Frame force evaluation and widespread yielding

The 12-story Ridgecrest case took **2.113 s on CPU** and **1.878 s on hybrid CUDA** after the row changes. CPU was faster on a new, smaller frame with yielding at every beam end. A high count of changing equations can make the reduced GPU solve expensive even for a small model.

## Reading the single-history graph

The [graph](results/ridgecrest-history.svg) uses one frame with 1,848 independent equations and 48 beam-end hinges. Every point includes all 2,201 steps of the same two-component CI.CLC motion. We use fresh processes from launch through exit, including gravity and response output. Independent output checks and separate instrumented runs are excluded. The [history](results/history.json) stores times in seconds, binary hashes and the common model and reference digests. The first four points use three trials per backend. Later points use five. The [four-worker history and size sweep](PARALLEL.md) use separate measurements.

| Build | Solver revision | What changed |
|---|---|---|
| Baseline | `3728b86` | Prior release measured in the [correction study](results/corrections-recorded-frame.json) |
| Graphs | `e41537d` | [Worker-local CUDA graphs and early submission](CORRECTIONS.md) |
| Forces | `19c5e84` | [Paired stiffness and damping products](FORCES.md) |
| Elastic CPU | `169cb7c` | [Elastic Cholesky anchor, pivoted GPU corrections and story force recovery](PIVOTS.md) |
| Startup | `8f719b8` | [Overlapped initialization and shared symbolic analysis](SETUP.md), using the README run at `96ad3d5` |
| Row groups | `c9dbefd` | Four independent rows per force group and grouped equation checks |
| Short rows | `6db00e4` | [Direct CUDA projection for short rows](INITIAL_STRESS.md), retaining modified Newton |
| Tower | `7fc7d6c` | [Larger sparse frames, bounded batches and compensated corrections](TOWER.md). The history still times the same Ridgecrest frame. |
| Device rows | `5af7e0e` | [CUDA equilibrium and earlier precision recovery](EQUILIBRIUM.md) on frames above 16,384 equations. The smaller Ridgecrest graph is a regression control. |
| Cyclic | `5197c13` | [Optional cyclic deterioration](CYCLIC.md) and [resident correction loads](RESIDENT.md). The Ridgecrest control retains bilinear hinges. |
| Hinge pairs | `743e6b9` | [One correction per independent hinge](PAIRS.md) on large initial-stress frames and [prescribed compression](AXIAL.md). Neither feature is active in the Ridgecrest control. |

The chart tracks the CPU configuration used for production comparisons at each milestone. The large CPU reduction at **Elastic CPU** includes switching from `condensed` to `elastic_condensed`. Both require localized changes. CUDA uses `sparse` throughout. All use adaptive modified Newton. Build spacing is ordinal. Measurements come from separate sessions on the same Ryzen 7 3700X and RTX 5060 Ti workstation. Host affinity, background work and cache state can vary. Use paired trials to attribute a change to a specific optimization.

### Paired run on 23 December 2026

Five rotated process launches per build and backend compared `8f719b8` with `c9dbefd` on Linux, Rust 1.100.1 and NVIDIA driver 620.85.02. The single-motion processes used CPUs 0–7 and one history worker. Suites used one worker per motion. The [refresh protocol](SETUP.md#refresh-the-readme) includes the hash and numerical checks.

| Ridgecrest, 12 stories | Before, median (range) | After, median (range) | Time saved |
|---|---:|---:|---:|
| Elastic CPU | 2.227 s (2.195–2.230) | 2.113 s (2.110–2.132) | 5.1% |
| Hybrid CUDA | 1.958 s (1.893–1.978) | 1.878 s (1.805–1.917) | 4.1% |

The CUDA ranges overlap. On the eleven-motion pulse suite the CPU median fell from 0.759 to 0.677 s. Hybrid CUDA rose from 0.859 to 0.865 s (0.7%), also with overlapping ranges. On the four simultaneous 48-story motions, the new medians **including verification** were 3.609 s on CPU and 1.820 s on hybrid CUDA. The 1.98× ratio remains below the [3× pilot target](../../docs/seismic/roadmap.md#current-priorities).

Separate profiles on the 12-story Ridgecrest case with hybrid CUDA put force evaluation at 209.3 → 148.2 ms and full-equation verification at 211.8 → 193.9 ms. On CPU these phases took 212.4 → 152.7 ms and 214.5 → 195.4 ms. These are individual instrumented observations. The integrator and verification run on the host for both backends.

[Force evaluation](../../src/structure/linear.rs) now groups four rows of similar length. Each lane visits its coefficients in the original column order. It gathers displacement and velocity together and accumulates stiffness and damping separately. Shorter rows have zero padding. The compensated path still retains addition and product roundoff. The full linear check reads the original tangent, including all remaining entries after the four-entry groups. It preserves each row's signed sum, absolute scale and global noise allowance. [The integrator](../../src/structure/history.rs) reuses the tangent allocation, restores every coefficient from the elastic operator and reuses the inertia vector for the residual.

Both builds reproduced the previously checked numerical digests on every timed README case, separately by backend. [Ridgecrest refinement](results/rows-refinement.json) on the irregular five-story frame checked 10, 5, 2.5 and 1.25 ms steps against OpenSees at the matching resolution. The maximum normalized channel error was 4.79 × 10⁻¹¹. Absolute bounds also applied at every sample.

## Three recorded stations with widespread yielding

The [four-story test](stations.py) uses a two-by-two-bay frame with 36 P–Δ columns. Floor beams transfer lateral loads without a rigid diaphragm constraint. Both ends of all 48 beams have independent bilinear rotational springs. Their 75 kN·m yield moment was chosen to exercise many simultaneous changes. This is a numerical stress test with synthetic geometry and properties. There is no project calibration.

The model has 312 independent equations. Changes can affect 240 of them. The CPU condensation methods require fewer than half the equations to change, so we used full sparse CPU LU. CUDA used the sparse elastic anchor with pivoted dense updates. The GPU workers shared gravity, and the full CPU workers each solved gravity. Each backend ran three workers for three motions. Timings include all three motions.

| Backend | Process time | With independent checks | Runs |
|---|---:|---:|---:|
| [OpenSees CPU](results/rows-stations-opensees.json) | 19.775 s | — | 3 |
| [Fast-FEA sparse CPU](results/rows-stations.json) | **1.645 s** | **3.104 s** | 3 |
| Fast-FEA hybrid CUDA | 2.141 s | 3.625 s | 3 |

The [OpenSees comparison](opensees_suite.py) ran three concurrent OpenSeesPy 3.8.0.0 processes on CPU, requesting one thread per process with UmfPack, RCM and Newton. The complete response digest matched the independent archive on all three runs. The comparison checks each backend against the same signed OpenSees histories, after verifying all six process outputs per backend across the two builds. Solver methods and convergence criteria differ. All times are medians. The largest normalized error in any compared channel was 1.68 × 10⁻¹¹ across both Fast-FEA backends. Each sample also passed its absolute error limit. Including verification adds loading, hashing and checking all requested signed histories. It accounts for nearly half of the checked CPU time. All 96 hinges dissipated energy in each motion. No cutbacks or full GPU retries occurred.

| Recording | East and north input window | Reduced matrix order | GPU factorizations |
|---|---|---:|---:|
| CI.CLC | 225–245 s | 72–182 | 3,374 |
| CI.CCC | 30–50 s | 72–240 | 3,949 |
| CI.TOW2 | 24–44 s | 72–227 | 3,591 |

These are three sites in the same July 2019 Ridgecrest earthquake. Each time window starts relative to its station file. The [gmprocess 2.9.1 demo](https://pypi.org/project/gmprocess/2.9.1/) supplies uncorrected CGS accelerograms in `demo/ci38457511/raw`. We reused the [existing CLC record](ACTIVE_ROWS.md#recorded-motion-and-independent-checks). For CCC and TOW2 the extractor checks the source SHA-256, timestamps, sample counts, orientations and units. It converts g to m/s² using 9.80665, keeps 2,001 paired samples at 100 Hz, prepends zero and appends 200 zero pairs. There is no filtering or amplitude scaling. The windows exercise the solver and are unsuitable for design recommendations.

## Reproduce

Use the [OpenSees environment](README.md#verification-and-timing) and the [CUDA build](../../README.md#run-a-solve). Set `OLD` to the previous release executable. The first command generates independent OpenSees histories before timing. The loop then times three fresh OpenSees process groups. To reuse them in later trials add `--reference runs/stations/reference.json` with a new output directory.

```sh
PY=.venv-seismic/bin/python
"$PY" benchmarks/seismic/throughput.py --stations --workers 3 --repeat 3 \
  --binary target/release/fast-fea --baseline-binary "$OLD" --out runs/stations
for i in 1 2 3; do
  "$PY" benchmarks/seismic/opensees_suite.py --experiment runs/stations \
    --workers 3 --out "runs/stations-opensees-$i"
done
```

The clipped channels are in the repository. To re-extract them from the original wheel and compare decompressed values, run the following commands.

```sh
"$PY" -m pip download --no-deps --only-binary=:all: gmprocess==2.9.1 -d runs/source
python3 benchmarks/seismic/stations.py runs/source/gmprocess-2.9.1-*.whl \
  --out runs/source/stations.json.gz
gzip -dc runs/source/stations.json.gz | cmp - <(gzip -dc benchmarks/seismic/ridgecrest-stations.json.gz)
```
