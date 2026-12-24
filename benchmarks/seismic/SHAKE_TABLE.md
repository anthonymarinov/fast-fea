# What the experiments say about model accuracy

**The current simplified models are inadequate for predicting these tests.** A two-story shear model underpredicted every earthquake roof peak. A bilinear rotational spring overstated the signed work in each of three column replays. These are useful limits on engineering use. They also give us repeatable targets for improving the model while checking the solver independently.

## Shaking a two-story steel frame

We used [Balaskas, Lenzen, Kolisch, Hoffmeister and Klinkel, RWTH Aachen, 2024](https://doi.org/10.5281/zenodo.14173245), including the instrumentation diagram and load protocol list. The [associated paper by Balaskas, Vulcu, Hoffmeister and Butenweg, COMPDYN 2023](https://doi.org/10.7712/120123.10417.20759) describes the experimental design. The specimen has semi-rigid connections, two floors at story heights of 2.02 and 1.76 m, and three secondary oscillators on the upper floor. This is a laboratory frame, separate from the 35-story benchmark.

### What was fixed before predicting the earthquakes

* Fit only the two floor accelerometers on protocol 5, the pre-earthquake 1–50 Hz white-noise test. The fit minimizes the total squared time-history error across both channels. The [driver](shake_table.py) writes the calibrated deck before opening earthquake files. No earthquake records, displacement channels, time shifts or per-event gain adjustments enter the fit.
* Use two horizontal degrees of freedom with fixed floor rotations. Guided elastic columns give story stiffness `12 E Iz / h³`. The acceleration fit identifies stiffness per unit mass and an effective mass ratio. It cannot identify absolute mass. The 1,000 kg first-floor normalization is arbitrary. Fitted upper/lower mass ratio is 1.590, story stiffnesses per unit first-floor mass are 1,501 and 4,263 s⁻², and Rayleigh coefficients are 1.356 s⁻¹ and 0.0000844 s. The resulting frequencies are 3.583 and 14.180 Hz. These parameters belong to this reduced model. Do not infer member properties or physical base reactions from them.
* Use the recorded table acceleration at 400 Hz, one direction, from rest. Remove each channel's full-capture mean. Prepend a zero sample for initialization and exclude it from scoring. Preserve all subsequent samples without filtering, alignment searches, rescaling or trimming. This is an offline, retrospective split. No independent party concealed the data.
* Compare absolute acceleration at Axis A–A and **interstory displacement**, in mm. The transducers have the opposite sign under the convention inferred from protocol 5. Use Dis_0 − Dis_1 and Dis_1 − Dis_2. The measured series include instrument noise. The zero-mean convention precludes a claim about permanent set.
* Independently solve the two-mode response in SciPy with generalized eigenvectors, modal participation and bilinear-transformed continuous transfer functions. This checks signs, units, guided stiffness, time integration, damping and reported channels. A mismatch of 10⁻⁷ m/s² or 10⁻⁶ mm fails the run. Numerical agreement alone says nothing about the adequacy of two degrees of freedom.

### What happened

Across the twelve held-out earthquakes (245,886 measured time samples), the maximum absolute difference between Fast-FEA CPU and the independent modal calculation was 1.05 × 10⁻¹² m/s² and 1.14 × 10⁻¹² mm, rounded up. The [record-by-record scores](results/shake-table.json) tell a different story about the experiment.

| Quantity | Median absolute peak error | Median relative L2 error | Median signed correlation |
|---|---:|---:|---:|
| First-floor acceleration | 43.5% | 1.076 | 0.369 |
| Roof acceleration | 58.9% | 1.034 | 0.375 |
| First-story displacement | 12.7% | 1.082 | 0.359 |
| Second-story displacement | 59.5% | 0.925 | 0.382 |

Each event gets equal weight. The signed peak error is 100 times the predicted absolute maximum divided by the measured absolute maximum, minus 100. Relative L2 divides the norm of the signed difference by the measured norm. Correlation uses the full aligned histories. A close peak can hide the wrong waveform.

| Earthquake protocol | Measured roof peak (m/s²) | Predicted (m/s²) | Peak error |
|---|---:|---:|---:|
| 7 · San Lorenzo | 7.34 | 6.57 | −10.6% |
| 8 · Quarantoli | 26.17 | 7.10 | −72.9% |
| 9 · Mirandola | 25.80 | 9.84 | −61.8% |
| 10 · Novi di Modena | 9.68 | 6.27 | −35.2% |
| 11 · Friuli | 21.55 | 15.45 | −28.3% |
| 12 · Kreta | 6.10 | 4.57 | −25.0% |
| 13 · Lefkada | 43.64 | 15.93 | −63.5% |
| 14 · Imperial Valley | 23.24 | 6.12 | −73.7% |
| 15 · Chi-Chi | 5.86 | 3.47 | −40.8% |
| 16 · Kobe | 28.67 | 10.48 | −63.5% |
| 17 · Loma Prieta | 24.58 | 9.69 | −60.6% |
| 18 · Northridge | 33.14 | 14.19 | −57.2% |

Three additional white-noise controls (protocols 6, 19 and 20, 269,669 samples) had roof correlations of 0.891, 0.716 and 0.883. Under earthquakes, the median dominant roof-response frequency in the 2–6 Hz band was 3.37 Hz measured and 3.56 Hz predicted. This post hoc diagnostic uses Welch spectra with 8,192-sample segments and 75% overlap. Excitation also shapes these peaks. This evidence cannot separate joint flexibility, damping, amplitude dependence, secondary systems, prior loading and sensor effects, or establish damage.

### Reproduce the frame test

The source and derived RWTH scores are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The tables above and JSON are adaptations produced by centering, differencing and scoring the recordings. The original time series stay outside Git. We used Python 3.12, NumPy 2.5.5 and SciPy 1.18.1. The optional scientific packages are only needed for the lab replay and related numerical tests.

```bash
set -eu
q=runs/lab
mkdir -p "$q"
python3 -m venv "$q/env"
p=$q/env/bin/python
"$p" -m pip install numpy==2.5.5 scipy==1.18.1
curl -fL 'https://zenodo.org/api/records/14173245/files/Data_v1.0.0.zip/content' -o "$q/Data.zip"
cargo build --release --locked
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$p" benchmarks/seismic/shake_table.py \
    "$q/Data.zip" target/release/fast-fea "$q/holdout"
"$p" -m unittest discover -s benchmarks/seismic -p test_engineering.py
```

The driver checks the archive SHA-256, instrument names, grid, finite values and modal errors. It requires a fresh output directory. Expect small differences in fitted parameters across scientific libraries. The checked-in run used the CPU backend of the CUDA-enabled binary.

## Replaying measured steel-column rotations

We used [Cravero, Elkady and Lignos (2020)](https://doi.org/10.1061/%28ASCE%29ST.1943-541X.0002499) and the authors' [experimental data at a pinned revision](https://github.com/amaelkady/Steel-Columns-Test-Data/tree/1562c914b29b019bb0472eab7c1e6fb719a57a63). The [Rust example](../../examples/column_replay.rs) feeds the measured rotation into the same bilinear law used on CPU and GPU. This is an exploratory component comparison conditioned on the rotation history. It does not predict rotation. A column base moment versus chord rotation includes member flexure, axial load and other effects absent from an isolated rotational spring.

For each specimen subtract the first rotation and moment, convert kN·m to N·m and identify a spring from the prefix through the first absolute 0.015 rad excursion. Fit stiffness through the origin up to the first 0.003 rad excursion, use the prefix absolute peak moment as an estimate of yield and assume a 2% post-yield slope. Retain plastic state across the split. Score all later points, with no unloading reset. The choices are screening assumptions made after inspecting the experimental traces. The later samples are not a blind specimen-level validation.

| Specimen | Later samples | Measured / predicted absolute peak (kN·m) | Relative L2 moment error | Measured / predicted work (kJ) |
|---|---:|---:|---:|---:|
| A3 | 35,589 | 369 / 435 | 72.5% | 67.5 / 111.9 |
| B3 | 21,524 | 817 / 863 | 84.6% | 150.9 / 183.5 |
| C3 | 29,204 | 854 / 898 | 81.4% | 205.5 / 349.1 |

[Work](results/columns.json) is the signed trapezoidal integral of base moment against the measured rotation increments, including the interval across the split. These paths can be open, so this includes changes in recoverable energy. It should not be compared directly with the spring's plastic dissipation counter. The full measured histories stay with their provider under its [license](https://github.com/amaelkady/Steel-Columns-Test-Data/blob/1562c914b29b019bb0472eab7c1e6fb719a57a63/LICENSE).

```bash
set -eu
q=runs/columns
mkdir -p "$q"
src='https://raw.githubusercontent.com/amaelkady/Steel-Columns-Test-Data/1562c914b29b019bb0472eab7c1e6fb719a57a63'
for id in A3 B3 C3; do
    curl -fL --retry 3 "$src/Cravero%20et%20al%20(2020)/$id.txt" -o "$q/$id.txt"
done
cargo run --release --locked --example column_replay -- "$q" > "$q/results.json"
python3 benchmarks/seismic/lab_results.py "$q"
```

The second command checks every reported metric using a separate Python backstress return map and a compensated work integral. It verifies numerical replay of the specified law. The discrepancy with measured moments remains.

## What evidence to obtain next

1. **Reconstruct the specimen.** Ask the experimental team for as-built joint moment–rotation data, diaphragm and connection details, oscillator properties, signal processing, transducer polarity and the actual sequence of tests. Reconcile units, offsets and mass inventory first. Compare a 3D model and the shear model on the same excitations. Treat all these public comparisons as development data from now on.
2. **Check nonlinear mechanisms separately.** Use complete specimens for calibration and reserve different specimens or loading protocols for evaluation. Match axial load, boundary conditions and moment definition. Track unloading stiffness, pinching, strength loss, axial shortening and signed loop work. Check mesh and time-step sensitivity before attributing residual error to hysteresis. The [Hartloper et al. coupon archive](https://doi.org/10.5281/zenodo.6965147) offers a separate material-level test for future fibers.
3. **Arrange a blind review.** Have a partner engineer hold back measured channels from a different building or test. Agree in advance on allowable errors for drift, acceleration, residual deformation, connection demands, timing and missing channels, with instrument uncertainty and the engineering decision recorded. Freeze the inputs, code revision and predictions before release. Publish misses and investigate each change to an engineering decision.
4. **Qualify a specific intended use.** Repeat on two partner-approved models with full record suites, damping alternatives, convergence logs and an independent reviewer. Maintain a signed discrepancy log and regression cases. No project design, collapse prediction or safety conclusion follows from the current comparisons.
