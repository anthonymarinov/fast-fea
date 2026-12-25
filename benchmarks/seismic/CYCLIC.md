# Cyclic deterioration comparison

## Frozen evaluation protocol · 25 December 2026

This experiment asks whether a simple accumulated-rotation law improves the signed moment history over the [bilinear replay](SHAKE_TABLE.md#replaying-measured-steel-column-rotations) in a second experimental program. It is a retrospective comparison. The recordings are public. We inspected the headers and early calibration ranges before choosing the split.

**Development.** Use only the three previously scored Cravero, Elkady and Lignos (2020) specimens A3, B3 and C3 to estimate deterioration. Give each specimen equal weight in the mean squared relative L2 error of its later signed base moments. A piecewise linear multiplier on the undamaged response gave a smaller training error with cumulative absolute plastic rotation in radians than in multiples of the estimated yield rotation. The fitted onset was effectively zero, capacity 0.27137 rad and residual fraction 0.27624. Freeze the rounded values **0 rad, 0.27 rad and 0.28** for both development and transfer. No event-specific deterioration fitting.

**Transfer.** Include every base-end record in the [Elkady and Lignos (2018) directory at the pinned source revision](https://github.com/amaelkady/Steel-Columns-Test-Data/tree/1562c914b29b019bb0472eab7c1e6fb719a57a63/Elkady%20and%20Lignos%20%282018%29/Base%20end%20moment-chord%20rotation%20response). This gives C1, C2, C3 and C5 through C10. C4 is absent. The two programs have different specimens named C3. Keep their input folders separate.

For every record, preserve the existing first-sample offset correction. Estimate stiffness from the first excursion below 0.003 rad and yield moment from the absolute peak up to and including the first absolute 0.015 rad crossing. Keep the original 2% hardening. Replay the full rotation history through each law, carrying state over the split. Only score subsequent moments. Both laws see identical rotation inputs and specimen-specific early data. The comparison tests transfer of deterioration parameters conditional on these inputs.

**Primary outcome.** Report all nine later-history relative L2 errors, their median for each model, and the number improved. Also report peak and signed work errors, including the interval across the split. Treat regressions and changes of sign as evidence about applicability. Leave the bilinear spring as the default regardless of the result. This is a phenomenological column proxy with no explicit axial interaction, local buckling, biaxial response or fracture.

## Transfer results

All nine reserved tests improved on signed moment history. The median relative L2 error fell from **78.0% to 40.0%** on 388,017 scored samples. The median absolute error in signed work fell from **74.0% to 23.1%**. Peak prediction got worse on five specimens. Median absolute peak error rose from **7.45% to 10.00%**. The new law underpredicted eight of nine peak magnitudes, including a 19.4% shortfall for C9. These errors rule out treating this fit as a design calibration.

Each arrow goes from bilinear to deteriorating. Peak and work columns show signed percentage error relative to the measurement. Peak means maximum absolute moment over the scoring segment. Work integrates signed moment against signed rotation by the trapezoid rule. It includes changes in stored energy and differs from a material dissipation counter. Relative L2 uses the Euclidean norm of the signed errors divided by the measured moment norm. Each specimen contributes one value to each median.

| Program | Specimen | Scored | History error | Peak error | Work error |
|---|---|---:|---:|---:|---:|
| Development | A3 | 35,589 | 72.5% → 21.9% | +17.7% → -0.7% | +65.8% → -5.7% |
| Development | B3 | 21,524 | 84.6% → 37.8% | +5.7% → -1.5% | +21.6% → -19.6% |
| Development | C3 | 29,204 | 81.4% → 31.9% | +5.1% → -9.8% | +69.9% → -22.6% |
| Transfer | C1 | 18,133 | 94.2% → 55.0% | +6.7% → -3.3% | +88.3% → -16.5% |
| Transfer | C2 | 11,022 | 175.7% → 62.9% | +84.0% → +23.7% | +130.6% → +19.2% |
| Transfer | C3 | 51,226 | 75.7% → 31.0% | +4.3% → -4.7% | +72.2% → -32.4% |
| Transfer | C5 | 63,143 | 50.9% → 43.8% | +7.4% → -12.0% | +51.9% → -32.4% |
| Transfer | C6 | 33,247 | 39.5% → 31.5% | -1.3% → -10.0% | +42.2% → -26.6% |
| Transfer | C7 | 30,278 | 73.6% → 32.2% | +10.4% → -13.1% | +74.0% → -31.1% |
| Transfer | C8 | 63,130 | 78.0% → 46.5% | +23.6% → -2.5% | +84.3% → -22.2% |
| Transfer | C9 | 46,947 | 86.9% → 40.0% | +4.7% → -19.4% | +111.6% → -23.1% |
| Transfer | C10 | 70,891 | 78.5% → 39.4% | +14.4% → -4.3% | +70.1% → -22.2% |

[Checked scores and hashes](results/cyclic.json) · [Development paper](https://doi.org/10.1061/%28ASCE%29ST.1943-541X.0002499) · [Transfer paper](https://doi.org/10.1061/%28ASCE%29ST.1943-541X.0001937) · [EPFL RESSLab catalog](https://resslab-hub.epfl.ch/docs/data/columns/)

The experiments prescribe measured chord rotation to a single rotational spring. They test conditional base moment prediction. A column's chord rotation includes flexure along the member. Directly assigning its fitted stiffness to a beam-end hinge could count flexibility twice. Early calibration uses measured moments on each specimen. The later response was withheld for the transfer tests. The development estimates and transfer scores are reported separately.

## Optional spring law

Add this member to an existing rotational spring to reproduce the test parameters.

```json
"deterioration": {
  "onset_rad": 0.0,
  "capacity_rad": 0.27,
  "residual_fraction": 0.28
}
```

Omitting the object retains the original bilinear response and history fields. With it, the onset defaults to zero. Capacity must exceed the nonnegative onset, and the residual fraction must lie strictly between zero and one. Capacity marks the start of a residual plateau. This law cannot predict fracture or loss of axial support. The OpenSees reference generator rejects these inputs because its Steel01 comparison covers bilinear behavior only.

The [shared mechanics implementation](../../crates/mechanics/src/structure/mod.rs) stores accumulated absolute slider plastic rotation $z$ in radians. Each trial starts at the last committed state. The multiplier $g$ is 1 up to onset, falls linearly to the residual fraction at capacity and stays there. Both parallel branches lose stiffness and strength. For the undamaged moment $M_0$ and tangent $K_0$, the trial returns

$$
M = g M_0, \qquad K_t = g K_0 + M_0 (dg/dz)(dz/d\theta).
$$

The last factor is zero during elastic unloading and the sign of the plastic increment during plastic loading. The tangent can be negative. The implementation uses the plateau derivative at the two knots. The recoverable energy is $gU_0$. With hardening ratio $b$ and yield moment $Y$, the loss increment integrates $(1-b)Yg\,dz - U_0\,dg$ over the plastic excursion, splitting at both knots. A checkpoint retains the accumulated rotation. Output includes `cumulative_plastic_rad` on enabled springs and `dissipated_j` includes both sliding and stiffness loss.

The [independent Python check](cyclic.py) uses a backstress return map. It computes loss from the external work on each plastic segment minus the change of stored energy. Simpson integration is exact here because the scaled moment is at most quadratic between knots. For both laws at all 924,949 samples, the largest discrepancies from the [Rust replay](../../examples/column_replay.rs) were 1.19 × 10⁻⁸ N·m in moment, 4.78 × 10⁻¹⁵ rad in accumulated rotation and 1.26 × 10⁻⁸ J in dissipation. The [mechanics tests](../../crates/mechanics/tests/structure.rs) also compare the tangent with force differences and check work against fine numerical quadrature across reversals.

## Reproduction

Run from the repository root. Keep the two source folders distinct. The authors host the [original data and license](https://github.com/amaelkady/Steel-Columns-Test-Data/tree/1562c914b29b019bb0472eab7c1e6fb719a57a63). This repository stores scores and input hashes. The optional fit used NumPy 2.5.5 and SciPy 1.18.1. Omit `--fit` for a standard-library-only audit. The fit uses only development files and does not modify the frozen constants. It gives RMS relative history errors of 0.31240 with absolute rotation and 0.32843 with yield-normalized rotation.

```bash
set -eu
q=runs/columns-study
mkdir -p "$q/development" "$q/transfer"
src='https://raw.githubusercontent.com/amaelkady/Steel-Columns-Test-Data/1562c914b29b019bb0472eab7c1e6fb719a57a63'
for id in A3 B3 C3; do
    curl -fsSL --retry 3 "$src/Cravero%20et%20al%20(2020)/$id.txt" -o "$q/development/$id.txt"
done
for id in C1 C2 C3 C5 C6 C7 C8 C9 C10; do
    curl -fsSL --retry 3 "$src/Elkady%20and%20Lignos%20%282018%29/Base%20end%20moment-chord%20rotation%20response/$id.txt" -o "$q/transfer/$id.txt"
done
cargo run --release --locked --example column_replay -- \
    "$q/development" "$q/transfer" --trace > "$q/records.ndjson"
python3 benchmarks/seismic/cyclic.py "$q/development" --fit \
    --transfer "$q/transfer" --traces "$q/records.ndjson" --output "$q/checked.json"
cmp "$q/checked.json" benchmarks/seismic/results/cyclic.json
```

The example also accepts two folders without `--trace` to print scores only. A single folder retains the original three-column replay. The trace columns contain predicted moment, accumulated slider rotation and dissipated energy. The baseline keeps its accumulated rotation channel at zero. The audit checks every trace point and recomputes the split, fit and aggregate errors. A byte comparison additionally requires identical floating-point formatting and roundoff on the machine running the check.

## Tower integration

As a numerical stress test, enable the frozen multiplier on **all 560 beam-end hinges** of the [35-story model](TOWER.md). Retain the original stiffness, yield strength and hardening ratio of each hinge. This deliberately transfers a column proxy to a different use. The results test stability, computation and reproducibility. There is no physical building validation or OpenSees reference for this law.

The 200-step test starts from rest with the [paired segment](RESIDENT.md#paired-measurements). For the 400-step test interpolate both accelerations linearly between the original samples. The model, gravity and two-second duration remain unchanged. The reported times cover one launch per backend through output, with other jobs sharing the machine. These short runs include startup.

| Time step | CPU | Hybrid CUDA | CPU / CUDA | Peak drift | Peak base shear | Total hinge dissipation |
|---|---:|---:|---:|---:|---:|---:|
| 10 ms | 82.65 s | 17.02 s | 4.86× | 0.63497% | 25.26494 MN | 1.17130 MJ |
| 5 ms | 135.83 s | 25.21 s | 5.39× | 0.63335% | 25.25887 MN | 1.17575 MJ |

Both grids yielded the same 512 hinges. Relative to the coarse grid, peak drift decreased 0.256%, peak base shear decreased 0.024% and total dissipation increased 0.379%. These are differences between two time steps. A convergence order or engineering error bound would require more evidence. The maximum accumulated slider rotation reached 0.02524 rad, well below the 0.27 rad plateau. The column replays and material tests exercise deeper degradation.

The [independent tower audit](tower_audit.py) recomputes every hinge state, work, mass motion, kinetic energy and floor force balance. The worst CPU versus CUDA signed normalized discrepancy was below 2.57 × 10⁻¹³ on both grids. Both completed without cutbacks. At 10 ms the CPU requested 965 corrections and CUDA 966. At 5 ms they requested 1,779 and 1,781. Iteration counts can differ while equilibrium and response checks pass. Continuously changing tangents required 930 refreshes on each backend on the coarse run. This is a priority for profiling.

[Raw timings, input hashes and checks](results/cyclic-tower.json) · [Runner](cyclic_tower.py) · [Reproduction steps](RESIDENT.md#reproduction)
