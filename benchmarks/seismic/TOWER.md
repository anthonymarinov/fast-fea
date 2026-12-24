# A 35-story steel tower and eleven recorded earthquakes

This page documents the first tower run at `6c718ca`. See [updated GPU timings and profiles](EQUILIBRIUM.md) for the same inputs and [experimental validation](SHAKE_TABLE.md) for the limits of the physical models.

**What changed.** The sparse solvers can now run a 101,150-equation frame with 560 yielding connections. The [measurements](results/tower.json) include a complete Northridge history, a shorter independent test on the same tower, eleven full two-component histories on a flexible frame and a queued GPU replay. The histories use SI units.

![Peak drift profile at the floor centers and a schematic of the primary framing](results/tower-drift.svg)

## Why this building

[PEER Report 2015/14](https://peer.berkeley.edu/node/1336) documents a welded steel moment frame built in San Francisco in 1971. The authors used OpenSees to study connection behavior, fracture and retrofit options. Chapters 3, 6 and 7 provide enough geometry, loading and modal information for a useful engineering check. [The generator](tower.py) builds a new, idealized structure.

| Feature | Published building or analysis | Benchmark assumption |
|---|---|---|
| Plan | 185 × 135 ft, 34 columns, typical 30 ft spans | Same footprint, six by four regular bays with 35 columns per level |
| Elevation | 35 stories, about 490 ft overall | 472 ft of modeled stories. Level 1 uses the 22 ft mezzanine height, levels 3 and 4 are 15 ft, level 32 is 17 ft, others 13 ft |
| Floor system | Rigid in-plane diaphragm. The study omitted gravity-only beams | Rigid in-plane constraint plus an explicit two-way beam grillage. Out-of-plane motion and rotations are free. Six intervals per bay give 925 floor intersections |
| Loads | Table 6.1 plus 25% of 100 psf live load, member and facade weight | 126 psf plus an assumed 40 psf for steel and cladding. Tributary nodal gravity loads, half area at edges and quarter at corners |
| Lateral behavior | Steel frame with detailed columns, panel zones and connection models | 1,225 P–Δ columns. Two bilinear end springs in each of eight exterior bays per floor, set 10% into the span. Post-yield stiffness is 3% of initial stiffness |
| Boundary conditions | Fixed at grade in the cited analysis | Fixed base. No podium, basement, soil, fracture, cyclic deterioration, connection slip or panel-zone deformation |

The deck has **33,530 joints, 64,365 members and 928,798 sparse matrix entries**. After restraints and ties it has 101,150 independent equations. Only 105 coordinates carry inertia. Each floor center carries both horizontal masses and polar inertia for a uniformly loaded rectangle. The total translational mass per direction is 65.82 million kg. The other coordinates participate in stiffness, gravity, damping and equilibrium. This workload stresses sparse assembly, cancellation at rigid constraints, repeated solves and nonlinear updates. It does not predict performance on a model with 100,000 inertial coordinates, distributed fiber plasticity or shell walls.

### What the modal check caught

In an early trial the beams bent about their weak axis under gravity. Fast-FEA and OpenSees agreed on response, yet an independent OpenSees eigenanalysis gave a **20.72 s** fundamental period. Orienting the sections correctly brought that to 6.84 s. We selected larger effective beam and column properties using the reported period as a scale check. This is a fit to one global quantity. It cannot validate other modes or nonlinear strength.

| Initial period, s | First | Second | Third |
|---|---:|---:|---:|
| PEER Table 7.1 | 4.697 (X) | 4.532 (Y) | 4.151 (torsion) |
| OpenSees, one floor interval per bay | 4.795 (Y) | 4.410 (X) | 3.765 (torsion) |
| OpenSees, three intervals | 4.787 | 4.406 | 3.762 |
| OpenSees, six intervals | 4.765 | 4.391 | 3.751 |

Changing the interval count adds secondary beams and changes floor stiffness. This tests sensitivity to floor representation. It is not a mesh convergence proof. The two translations appear in reversed order and the torsional period is about 10% short. The model lacks the vertical inertia needed to reproduce the report's vertical modes. We used Rayleigh damping on mass and initial stiffness with 1.71% at the **published** periods of 4.697 s and 0.358 s. Our 24th period is 0.247 s.

Steel uses E = 200 GPa and G = 77 GPa. Initial column area is 0.16 m² with equal second moments of 0.014 m⁴. Primary beams have area 0.056 m² and strong-axis second moment 0.007 m⁴. Initial connection stiffness is 1.5 GN·m/rad and yield moment 850 kN·m. The generator multiplies primary section properties and hinge properties by 1, 0.80, 0.62 and 0.46 starting at stories 1, 10, 19 and 28. These are assumed effective properties. Section compactness, strength checks, a calibrated fracture law and a project engineer's review remain open.

## What we ran on 24 December 2026

The workstation used a Ryzen 7 3700X and a GeForce RTX 5060 Ti. Each time is **one wall-clock measurement** from process launch through input, gravity, integration and output. CPU jobs and the GPU host used separate cores while other work was in progress. These samples characterize this workstation under shared load. Small time differences should be retested on an idle machine. The README's rolling benchmarks use separate repeated trials.

| Workload | OpenSees CPU | Fast-FEA CPU | Fast-FEA hybrid CUDA |
|---|---:|---:|---:|
| Tower, all 2,999 steps | No full run | 630.14 s | 225.19 s |
| Tower, peak window from rest, 48 steps | 662.00 s | 20.57 s | 7.51 s |
| Four-story frame, 11 complete records | 125.46 s | 7.73 s | 4.68 s |

For the tower each solver had one host core. OpenSees 3.8.0 used UmfPack, RCM, full Newton, a 10⁻¹² displacement-increment test and at most 30 iterations. Fast-FEA used `initial_stress`, CPU `elastic_condensed` or CUDA `sparse`, 20 corrections and `equilibrium_rtol = 1e-12`. Both used ten gravity increments and average-acceleration Newmark. Fast-FEA still evaluates forces, checks corrections and handles history on the CPU. Comparisons include differences in solver strategy, convergence tests, initialization and recording.

- **Full tower.** The 1994 Northridge Beverly Hills–Mulholland pair ran for 29.99 s including the initial interval from zero. CPU used 20,285 dynamic corrections and CUDA used 20,287, with at most seven in any step. Neither needed cutbacks or dense retries. Hybrid CUDA finished 2.80× faster. The largest normalized CPU–CUDA error was 1.96 × 10⁻¹³. Floor-center drift reached 1.416% in X at story 32 and 1.127% in Y at story 30. Roof-center translation peaks were 440 mm and 321 mm. The largest base shear component was 76.86 MN. All 560 springs yielded, with 28.49 MJ of total plastic dissipation. These are component maxima at potentially different times.
- **Independent tower comparison.** Taking samples 431–478 inclusive, numbered from 1, puts the largest horizontal acceleration vector at step 25. All solvers start this 0.48 s test at rest from gravity equilibrium. This excludes the earlier shaking and its plastic history. In this test 124 springs yielded. OpenSees spent 61.34 s on gravity and 599.16 s on 177 dynamic iterations. Its process time was 88.2× the hybrid CUDA time on this short test. The worst normalized error against OpenSees was 9.25 × 10⁻¹¹. No OpenSees full-record runtime or speedup has been extrapolated.
- **Eleven earthquakes.** Four single-threaded OpenSees processes averaged 3.19 busy cores over the batch. Fast-FEA used four workers on the same four cores, with one GPU on CUDA. Each case used the [four-story flexible frame](INITIAL_STRESS.md), 312 equations, 96 hinges and the same simultaneous X/Y input on all solvers. The worst normalized signed-channel error was 2.27 × 10⁻¹¹ over 50,943 steps. At least 88 springs yielded in every event.

### Earthquake selection and time-step sensitivity

The [HB-Risk FEMA P-695 far-field collection](https://sp3risk.com/ground-motion-sets/) supplies unscaled original PEER-NGA and sorted files. [events.py](events.py) pins both archives by SHA-256, checks the units, sampling interval and length in each AT2 header and requires every number to match the corresponding sorted file. The archives are two representations of the same source. We assigned the listed components to X and Y, converted g to m/s² with 9.80665 and prepended a zero pair. We retained every sample with no amplitude scaling, filtering or trimming.

The eleven distinct events are Northridge, Düzce, Hector Mine, Kobe, Kocaeli, Landers, Loma Prieta, Superstition Hills, Cape Mendocino, San Fernando and Friuli. Component codes, station paths and time grids are in [PAIRS](events.py). The [2017 PEER tall building guidelines, Chapter 6](https://peer.berkeley.edu/sites/default/files/final_tbi_report_10.9.2017_0.pdf#page=93) discuss at least eleven pairs **per target spectrum** for maximum considered shaking. This collection exercises workload diversity. No site hazard, spectrum matching or compliance evaluation was performed.

OpenSees failed to converge on Cape Mendocino at step 276 (5.52 s) on its 20 ms grid. Its displacement increment norm was 0.00227376 after 30 iterations. We added interpolated midpoints on both 20 ms records, Cape Mendocino and Landers, for every solver. All other records retained their 5 or 10 ms spacing. A further **5 ms** Cape Mendocino replay passed against OpenSees. Relative to 10 ms, peak drift rose 0.27% and peak base shear rose 0.78%. Agreement at one step size cannot bound integration error.

### Validation and resource limits

[Signed comparisons](measure.py) cover all saved displacements, rotations, horizontal absolute accelerations, drifts, story shears and hinge moments and rotations. Absolute tolerances are 10⁻¹⁰ m or rad and 10⁻¹⁰ drift ratio, 10⁻⁸ m/s², 10⁻⁴ N or N·m, plus a per-component normalized L2 limit of 10⁻⁴ with floors for nearly zero channels. Every step must be present and the work imbalance must stay below 10⁻⁵ J. The full-history reference for CUDA is Fast-FEA CPU. The two paths share assembly and constitutive code.

An independent [Python audit](tower_audit.py) integrates relative acceleration to recover center translation, recovers angular velocity from rotation, recomputes kinetic energy and drifts, and replays all hinge samples with a kinematic-hardening return map. It also estimates story equilibrium from mass above the cut, mass damping and the trapezoidal derivative of elastic shear. That last diagnostic approximates the geometric contribution as total weight times center drift. It omits twist coupled to unequal column forces. The CUDA discrepancy reached 130.3 N, or 1.70 parts per million of peak base shear, against a 10 ppm diagnostic limit. The separate direct signed shear comparison still uses 10⁻⁴ N. The checks do not replace project validation.

The original 16,384-equation cap excluded the tower. Simply lifting it exhausted the GPU block storage allowance. [Adaptive grouping and bounded batches](BACKSOLVE.md#limits-and-recovery) fit the dynamic operator into 10,418,838 of the allowed 16 million entries. The 1,225 influence columns contain 123,908,750 doubles. Using 82 at a time caps the GPU solve temporary at 63.3 MiB. Small equilibrium corrections are now retained even when they fall below one floating-point increment. Earlier trial runs had stopped at 1.11 s and 2.99 s. The convergence tolerances are unchanged.

In a separate instrumented test, four different 48-step windows from Northridge, Düzce, Hector Mine and Kobe took **17.59 s** in one GPU worker and **12.17 s** with the case order reversed and two workers admitted out of four requested. The 2,620 MiB solver budget included shared operators and private workspaces. Sampled process memory peaked at 1,326 and 1,398 MiB respectively. Every output history, accepted step, cutback and dynamic factorization count matched its serial digest. These are instrumented solver times. They do not enter the launch-to-exit table.

## Reproduce

Use the [OpenSeesPy environment](README.md#verification-and-timing), a CUDA release build and fresh output directories. The accelerograms and full result files stay local. The following downloads use the public archive links above. Review the provider's terms before redistributing any records.

```bash
set -eu
p=.venv-seismic/bin/python
s=benchmarks/seismic
r=runs/study
o=$r/results
mkdir -p "$o"
url=https://s3.us-west-2.amazonaws.com/static-assets.hbrisk.com/ground-motion-sets
curl -fL "$url/2b_ATC-63_Far-Field_GroundMotionAccelTextFiles_Unscaled_Original.zip" -o "$r/records.zip"
curl -fL "$url/2c_ATC-63_Far-Field_GroundMotionAccelTextFiles_Unscaled_Sorted.zip" -o "$r/sorted.zip"
cargo build --release --locked --features cuda
bin=target/release/fast-fea
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0-3 "$p" "$s/study.py" "$r" "$o" "$bin" controls
taskset -c 0-3 "$p" "$s/study.py" "$r" "$o" "$bin" events
taskset -c 1 "$p" "$s/study.py" "$r" "$o" "$bin" refine
taskset -c 7 "$p" "$s/tower_modes.py" "$o/modes.json"
taskset -c 4 "$p" "$s/study.py" "$r" "$o" "$bin" tower
taskset -c 0-3 "$p" "$s/tower_queue.py" "$r" "$o/giant" "$bin"
"$p" "$s/study.py" "$r" "$o" "$bin" collect
```

The commands serialize the studies to reduce cross-job interference. Adjust the CPU IDs and the queue's `--budget` for other hardware. Keep [the original snapshot](results/tower.json) for comparison. See [the current publication procedure](EQUILIBRIUM.md#reproduce-the-comparison) for the follow-up. Regenerate the README and charts with `python3 benchmarks/seismic/refresh.py --write`. The rolling benchmarks have their [own update procedure](SETUP.md#refresh-the-readme).

For a quick run, `python3 benchmarks/seismic/tower.py runs/study runs/preview --steps 10` writes a model and suite. For the original convergence experiment use `events.py SOURCE OUT --native`. The portable [three-story synthetic regression](../../tests/reference/seismic/tower-three.json.gz) exercises the same framing and hinge construction without any external records. Regenerate it with `tower_fixture.py OUTPUT.json.gz` under OpenSeesPy 3.8.0.0. Run `cargo test --release --locked --test structure floor_grillage` with and without `--features cuda`.
