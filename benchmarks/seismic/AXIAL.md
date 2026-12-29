# Constant axial compression and strong-axis moment

## Evaluation protocol frozen 28 December 2026

The previous [cyclic replay](CYCLIC.md) fitted each column's stiffness and yield moment to early measured moments. The new question is different. Given a section, its material strengths, **constant** applied compression and the entire measured chord rotation history, can a section-based estimate predict peak base moment more accurately if it includes axial interaction?

Before reading response values, select every test with `axial_lp = Constant`, `axis_of_bending = Strong` and a matching strong-axis file in [RESSLab Hub data at revision d083279](https://github.com/RESSLab-Team/resslab-hub-data/tree/d08327961b0c12531f87ca828ce050a8b4893566/columns). Exclude both previously studied programs in their entirety, including unused specimens. The metadata and file index give 92 tests across six other programs. Four Popov tests have no matching file. Include monotonic as well as cyclic tests and report each program separately. Report unusable data or exceptions. This retrospective public benchmark is separate from a partner-run blind test.

Use the [database conventions](https://resslab-hub.epfl.ch/docs/data/columns/) for strong-axis rotation in radians and moment in kN·mm, numerically equal to N·m. Align zero to the first sample and retain the supplied signs. Use applied compression `p`, not the gravity-only field. Use measured flange and web strengths and a doubly symmetric I-section of three rectangles, ignoring fillets. Estimate initial moment per chord rotation as the inverse of the sum of flexural and web shear compliances, $L_s/(3EI) + 1/(G A_w L_s)$, with the catalog shear span and measured elastic moduli. Use 2% post-yield stiffness throughout. No stiffness or strength fitting to moment histories, including their prefixes. Do not use the database response-derived parameters.

**Primary comparison.** Compare absolute peak moment error using fully plastic section capacity at zero compression versus the same stress-block calculation at applied compression. Use the bilinear law for both. Score each full history. Report the median absolute percentage error, individual results, improvement count and regressions. Preserve the sign of the peak error as a separate output. Also compare relative L2 of signed moments. Repeat the comparison with the [previously frozen deterioration multiplier](CYCLIC.md). Do not tune the parameters to these tests or select a different law per specimen. Report all four predictions.

The section calculation enforces axial equilibrium of rectangular stress blocks. It omits hardening at the section level, buckling, strain gradients before full yield, variable axial load, weak-axis bending and second-order effects within the specimen. The estimated stiffness is for the entire test's chord motion, unsuitable as a localized hinge stiffness in series with a flexible member.

## Results on six other programs

All 92 histories passed the input checks. The [individual scores](results/axial.json) include peak magnitude, signed fractional bias (predicted magnitude divided by measured magnitude minus one), relative L2 error of signed moments, sample counts and file hashes. Each specimen gets one vote. The protocol above was committed at `b92f03c` before scoring.

| Program | Tests | Peak error without compression | With compression | Improved / worse / tied | Signed history error without → with |
|---|---:|---:|---:|---:|---:|
| Cheng, Chen & Pan | 6 | 43.8% | 37.5% | 6 / 0 / 0 | 117.1% → 112.0% |
| MacRae | 7 | 22.1% | 28.8% | 2 / 5 / 0 | 65.5% → 32.4% |
| Nakashima et al. | 42 | 28.8% | 12.7% | 31 / 7 / 4 | 29.6% → 18.2% |
| Newell and Uang | 9 | 18.2% | 44.2% | 0 / 9 / 0 | 29.0% → 44.1% |
| Ozkula, Uang & Harris | 20 | 13.3% | 6.2% | 12 / 7 / 1 | 51.4% → 40.7% |
| Suzuki & Lignos | 8 | 12.1% | 9.7% | 5 / 3 / 0 | 79.6% → 65.4% |
| **All bilinear** | **92** | **20.6%** | **14.4%** | **56 / 31 / 5** | **45.6% → 32.5%** |
| All with frozen deterioration | 92 | 17.8% | 28.7% | 25 / 62 / 5 | 40.3% → 39.9% |

Peak error is the median absolute fractional bias. History error is the median of the individual L2 norms of the differences divided by the measured norms. The five ties are zero-compression controls. Compression reduced the predicted peak too far in **all nine Newell and Uang specimens**. The combined deterioration and compression model performed worse on peaks than either effect alone.

**Cyclic loading remains the main limitation.** Splitting the primary result by the catalog loading protocol after scoring gives the following diagnostic.

| Loading | Tests | Peak error without → with | Signed history error without → with | Improved / worse / tied on peaks |
|---|---:|---:|---:|---:|
| Monotonic | 43 | 31.1% → 12.9% | 31.3% → 18.5% | 32 / 7 / 4 |
| Cyclic | 49 | 17.0% → 19.1% | 56.0% → 44.9% | 24 / 24 / 1 |

The 42 Nakashima records contain only 387 of the 262,176 samples, with as few as five points in a record. They carry substantial weight in the specimen median. A sparse trace cannot establish unloading stiffness, energy loss or the true continuous peak. No records were removed. These data are now spent for blind evaluation. The [earlier 12 tests](CYCLIC.md) use a different calibration and scoring window. Their replay output stayed byte-identical.

## Spring input and scope

In a rotational spring, replace `yield_moment` with a single `axial_interaction` object. Set the global spring axis to the section's strong bending direction. Supply the localized stiffness and hardening ratio separately. The following is an illustrative spring between two coincident nodes.

```json
{
  "id": "column-end", "nodes": ["joint", "column"], "axis": "ry",
  "k": 200000000, "b": 0.03,
  "axial_interaction": {
    "depth_m": 0.3, "flange_width_m": 0.15, "flange_thickness_m": 0.01,
    "web_thickness_m": 0.007, "flange_yield_pa": 300000000,
    "web_yield_pa": 310000000, "compression_n": 700000
  }
}
```

At model construction [the mechanics library](../../crates/mechanics/src/structure/mod.rs) balances the plastic stress blocks about a neutral axis in the web or flange. The yield moment stays fixed throughout gravity and shaking. The solver rejects tension, load at or above section squash, invalid dimensions and ambiguous strengths. This parameter applies **no nodal force**. Specify gravity separately. There is no evolving axial-force feedback, buckling check or biaxial yield surface. Unmodified models retain their specified strengths. Do not apply the reduction to a strength already calibrated at the same load.

## Independent checks and reproduction

[The Rust example](../../examples/axial_replay.rs) receives rotations and mechanical inputs only. [The scorer](axial.py) calculates inertia by parallel axes, bisects the neutral axis, integrates stress over each block and checks every predicted moment against a separate backstress implementation. The largest difference across 1,048,704 predictions was 6.76 × 10⁻⁹ N·m or less. Measured moments stay in the scorer.

The [OpenSees fixture](../../tests/reference/seismic/axial-frame.json.gz) uses the three-story S1 pulse with 12 springs alternating 300 and 700 kN, exercising both neutral-axis locations. OpenSees 3.8.0 gets independently integrated strengths in Steel01. CPU and CUDA tests compare signed histories, first yield and inferred plastic work. Agreement checks numerical implementation only. It does not establish the physical suitability of Steel01 or the section model.

```bash
cargo build --release --locked --example axial_replay
python3 benchmarks/seismic/axial.py --data runs/axial-study --download
# Verify the archived scores offline
python3 benchmarks/seismic/axial.py
# Optional fixture regeneration in an environment with OpenSeesPy 3.8.0.0
python3 benchmarks/seismic/axial.py --frame
cargo test --release --locked --test structure axial
cargo test --release --locked --features cuda --test structure axial
```

The download reads the pinned [column catalog and strong-axis CSVs](https://github.com/RESSLab-Team/resslab-hub-data/tree/d08327961b0c12531f87ca828ce050a8b4893566/columns). The scorer checks the catalog hash and the ordered specimen IDs and content hashes before replay. Rerun without `--download` to use the local files.
