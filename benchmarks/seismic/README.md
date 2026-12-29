# Structural response histories

Start with the [101,150-equation tower](TOWER.md), [current CUDA measurements](EQUILIBRIUM.md) or the [shake-table and cyclic-column comparisons](SHAKE_TABLE.md). The examples reproduce numerical histories. The experimental comparisons identify substantial limitations in simple structural models.

The quickest check is a three-story steel frame shaken in two directions at once. Its 27 columns include P–Δ effects. Twelve beam-end springs yield and unload. The frames are synthetic and use SI units. A separate five-story frame uses a [recorded Ridgecrest ground motion](ACTIVE_ROWS.md#recorded-motion-and-independent-checks). The examples test numerical agreement with OpenSees. They have no project calibration or design approval.

From the repository root, run the following commands. Choose a fresh output directory each time.

```sh
cargo build --release --locked
target/release/fast-fea --analysis structure --backend cpu \
  --model benchmarks/seismic/s1-nonlinear.json \
  --suite benchmarks/seismic/s1-nonlinear-suite.json --out runs/s1
python3 - <<'PY'
import json
from pathlib import Path
folder = Path("runs/s1")
case = json.loads((folder / "manifest.json").read_text())["cases"][0]
h = json.loads((folder / case["file"]).read_text())["history"]
for d in h["drifts"]:
    print(d["nodes"], "peak signed X drift", d["peak"][0])
print("First yielding time in seconds", min(
    s["first_yield_s"] for s in h["springs"].values() if s["first_yield_s"] is not None
))
PY
```

CPU is the default. The [hybrid CUDA solver](CUDA.md) runs the linear solves on NVIDIA hardware. On frames with localized nonlinearities, use `"linear_solver": "condensed"` in the history input to compare the same row update on both backends. Set `"linear_solver": "sparse"` with `--backend cuda` to use [blocked sparse frame solves](BACKSOLVE.md) on larger frames. Use `"linear_solver": "elastic_condensed"` on CPU to compare against a [sparse Cholesky anchor with pivoted updates](PIVOTS.md). Benchmark the entire suite with its actual worker count.

## Checked examples

| Model | Suite | What to inspect |
|---|---|---|
| [B0](b0.json) | [Tip load and mode](b0-suite.json) | +5.625 mm tip displacement, −30 kN·m base moment and a single finite period of 0.516216348859 s. |
| [B1](b1.json) | [Portal](b1-suite.json) | Joint reactions and signed local member actions. The Rust tests also rotate the frame, release a beam end and remove the restraints. |
| [D1](d1.json) | [Two-story response](d1-suite.json) | Two lateral coordinates under a pulse and free vibration. A separate analytic B0 oscillator test halves the step twice. |
| [S1](s1.json) | [Roof load and nine modes](s1-suite.json) · [Elastic motion](s1-motion-suite.json) | Three rigid floors with eccentric mass, center and corner motion, drift and floor shear. |
| [Nonlinear S1](s1-nonlinear.json) | [Same paired motion](s1-nonlinear-suite.json) | 48 joints, 63 beams and columns, 12 hinges and 102 independent equations. Compare first yielding, reversal, plastic work and shear on all three stories. |
| [Irregular five-story frame](ridgecrest.json) | [China Lake east and north](ridgecrest-suite.json) | 2,202 samples, 20 hinges, 16 yielding. Check signed responses, dissipation, final drift range and [time-step sensitivity](ACTIVE_ROWS.md#time-step-sensitivity). |
| [48 stories, eight bays each way](BLOCKS.md#engineering-checks) | [Model, four paired pulses and OpenSees histories](../../tests/reference/seismic/frame-48-8.json.gz) | 12,000 equations and 48 story cuts. On the first pulse, 72 of 192 hinges yield and 44 reverse plastic direction. The release regression runs above the dense GPU recovery limit. |

The S1 pulse uses a 1.2 s sine-squared envelope, frequencies of 1.75 and 2.25 Hz and a 0.6 s zero-acceleration tail. The sampling interval is 0.02 s. The last drift sample is the response at 1.8 s. Free vibration can still be present at that time.

## Version 1 input

Each model has `version`, `units` set to `"SI"`, `nodes` and `members`. Constraints and springs are optional. IDs are strings. Global Z points up. The six components are always X, Y, Z, RX, RY and RZ. Use metres, radians, seconds, kilograms and newtons. Unknown fields and unsupported versions fail decoding.

- **Nodes** supply `id`, `xyz`, optional `fixed` names such as `["x","ry"]` and optional diagonal `mass` in kg and kg·m². Members have no implicit weight or mass.
- **Members** supply `id`, two ordered `nodes` and a `section`. A `beam` uses `e`, `g`, `area`, `iy`, `iz`, torsion constant `j` and a global `y` reference vector. Local X runs from I to J. Project Y normal to X and take Z = X × Y. A `truss` takes only `e` and `area`. Restrain unused rotations explicitly.
- **Beam options** include global rigid arm vectors `offsets` from each joint to its end, and two lists of released local rotations such as `"releases": [["rz"], []]`. Setting `p_delta` to true adds the small-rotation chord shear `N Δ / L` using current axial force, positive in tension. The consistent tangent includes changes in axial force. This formulation omits local curvature amplification within an element.
- **Constraints** of kind `equal` tie selected `dofs` on one `slave` to the same coordinates on a `master`. A `diaphragm` ties in-plane motion and RZ of a list of coplanar `slaves` to one `master`. Mass and forces pass through the same constraint transformation. Duplicate assignments and cycles are errors.
- **Springs** connect distinct coincident `nodes` about a global `axis` of `rx`, `ry` or `rz`. Supply an `id`, initial stiffness `k` in N·m/rad, positive `yield_moment` in N·m and post-yield stiffness ratio `0 ≤ b < 1`. For a strong-axis wide-flange spring under prescribed constant compression, replace `yield_moment` with [`axial_interaction`](AXIAL.md#spring-input-and-scope). It sets a fixed strength and applies no load. The [cyclic subset](AXIAL.md#results-on-six-other-programs) shows a higher median peak error with this option. Rotation is J minus I. Tie other coordinates separately. The default bilinear law has kinematic hardening. Optionally supply [`deterioration`](CYCLIC.md#optional-spring-law) with `capacity_rad`, `residual_fraction` and optional `onset_rad` to reduce strength and stiffness with accumulated plastic rotation. Enabled springs also report `cumulative_plastic_rad`. Both spring and beam flexibility contribute. The [measured column comparison](CYCLIC.md#transfer-results) shows worse peak predictions in five of nine transfer specimens. The experimental fit is unsuitable as a design default.

A suite has `version` set to 1 and a nonempty ordered `cases` array. Each case needs a unique `id` and a `kind`.

- `static` takes a `loads` map from joint ID to six global force and moment components. Results include full joint residuals before constraint elimination, so tied joints can report constraint forces. Local actions are the forces and moments applied to the member at its two ends.
- `modal` takes a positive `count`. The solver forms a symmetric flexibility problem from at most 1,024 active physical mass entries. Results contain mass-normalized shapes, periods in seconds and effective translational masses. Massless coordinates remain in equilibrium.
- `history` takes the `input` object below. This is the supported case for springs and P–Δ members. Static and modal cases use linear models.

| History field | Meaning and default |
|---|---|
| `dt_s`, `ground_xy_m_s2` | Positive sample interval and at least two simultaneous global XY acceleration pairs. Start at [0, 0]. Explicitly include any zero tail. |
| `watch` | Nonempty list of unique joint IDs. Output contains six relative displacement components `u` and horizontal absolute acceleration `absolute_xy_m_s2`. |
| `scale_xy`, `gravity` | Signed component factors, default [1, 1]. Gravity is a constant nodal load map, default empty. Apply gravity first, then maintain it during motion. |
| `rayleigh` | Nonnegative [α, η] in s⁻¹ and s. Use `C = α M + η K_initial`, including initial spring stiffness. Both coefficients default to zero. |
| `drifts` | Optional [bottom, top] joint pairs at identical plan coordinates. Output contains signed XY displacement differences divided by height and the largest absolute drift with its sign and time on each axis. |
| `residual_window_s` | Optional [start, end] in seconds on the sample grid. Requires drift channels and zero scaled excitation from start through the end of the record. Each drift reports the signed trapezoidal time mean, minimum and maximum on both axes. The range helps identify continuing free vibration. |
| `equilibrium_rtol` | Relative term in the Newton equilibrium test. Defaults to 10⁻¹⁰. Smaller positive values tighten the check. Scaling trials use 10⁻¹². |
| `story_cuts` | Optional map of cut names to member IDs. List all crossing members once, bottom to top, spanning the same elevations. Sum the horizontal forces those members exert on their lower joints. This excludes separate viscous forces. |
| `subdivisions`, `max_cutbacks` | 1 to 4,096 nominal steps per sample interval, default 1. Each rejected step can be bisected to depth 0 through 12, default 0. Interpolate acceleration linearly at each trial time. |
| `max_iterations`, `newton` | 1 to 100 corrections per dynamic attempt, default 20. The default `full` rebuilds a nonlinear tangent every correction. `modified` freezes geometry within one attempt and refreshes when a spring changes branch or the residual fails to halve. [`initial_stress`](INITIAL_STRESS.md) keeps gravity stress in the correction matrix across steps, updates the hinge tangent and switches to full Newton if progress slows. Gravity always uses full Newton. |
| `linear_solver`, `profile` | CPU defaults to pivoted `sparse` LU and supports `dense` through 512 equations. CUDA defaults to `condensed` where eligible and `dense` otherwise. Dense CUDA anchors support up to 4,096 equations. Explicit CUDA `sparse` and CPU `condensed` or `elastic_condensed` support up to 131,072, subject to [storage limits](BACKSOLVE.md#limits-and-recovery). Both CPU condensation options require at least one nonlinear row and fewer than half the equations affected. Every correction is checked against the full assembled sparse operator. Set `profile` to true for per-phase seconds. |

The integrator uses average-acceleration Newmark with β = ¼ and γ = ½. It starts at zero relative velocity and acceleration after gravity equilibrium. Nonlinear gravity uses ten increments. Each Newton trial evaluates every spring from the last accepted state. The force or moment residual on each reduced equation must be at most `1e-7 + equilibrium_rtol × sum of absolute load, internal, damping and inertia terms` in SI units. A failed attempt discards the trial. Failure to converge does not classify collapse.

## Reading a run

The one-line stdout summary points to `manifest.json`. Cases retain their input order even when `--threads` runs several records concurrently. Each successful case has a file named by its index. A failure produces a nonzero process exit and a manifest error. Check the manifest before reading results. Model and schema errors can stop setup before a directory is created.

A history result lists the accepted time steps, residual norms, corrections, failed attempts that triggered cutbacks and tangent refresh count after gravity (`dynamic_factorizations`). The [CUDA counters](CUDA.md#reading-device-counters) separate actual full and reduced LU work, including gravity. The `history` object samples the original record grid, including time zero. Drift peaks and first yielding include intermediate accepted steps. The work ledger integrates external, internal and damping forces by trapezoidal work on displacement increments. Kinetic energy uses the reduced mass. The balance checks discrete equilibrium. Hinge `dissipated_j` is cumulative plastic work and is already represented in the internal response. Do not add it again to the ledger.

The driver keeps selected histories in memory. Exhausted retries report the last accepted time and attempted step. Design-code checks remain outside the scope of the solver.

## Recover a long analysis

Enable checkpointing explicitly. Each worker writes a snapshot after the specified number of complete record intervals, at completion and when a Newton attempt exhausts its cutback budget. The following example resumes from a prior run into a fresh directory. A completed history is restored without repeating its dynamics.

```sh
target/release/fast-fea --analysis structure \
  --model benchmarks/seismic/s1-nonlinear.json --suite benchmarks/seismic/s1-nonlinear-suite.json \
  --checkpoint-every 30 --out runs/s1-original
target/release/fast-fea --analysis structure \
  --model benchmarks/seismic/s1-nonlinear.json --suite benchmarks/seismic/s1-nonlinear-suite.json \
  --resume-from runs/s1-original --out runs/s1-resumed
```

- Keep the original model file byte-identical and the same set of history IDs. Case order and worker count may change. The saved settings include the motion, gravity, damping, solver, output selections and time grid. You can increase `max_iterations` and `max_cutbacks` to retry a failed step. Existing accepted steps are retained. Changing a limit during recovery can produce a different grid from a fresh run with that limit.
- The source directory stays unchanged. `restart.json` indexes checkpoint files by case ID. A history without a saved file starts at gravity. Static and modal cases rerun. A checksum error fails the affected case. The digest protects against accidental corruption. Use only trusted local checkpoints.
- The saved state includes displacements, velocities, accelerations, hinge history, forces, work, extrema, output samples and pending subdivisions. A failed Newton trial contributes no response. Recovery may start between reporting times. Numeric factors are reconstructed. `restored_steps` counts accepted steps loaded from disk. A null value denotes a fresh start.
- Checkpoint writes replace the previous file after flushing and syncing a temporary file. Abrupt termination can lose work since the last complete snapshot. Each snapshot serializes the whole output prefix, so frequent saves on long records can dominate I/O and increase peak memory. Checkpointing is off by default.

The [restart regression](../../tests/structure.rs) exhausts retries during reversal at 0.91 s, resumes with one additional cutback level and checks every history, accepted step and cutback against a separate uninterrupted process. Another test reorders cases and checks rejection of changed inputs and damaged checkpoints.

## Verification and timing

See the [current CPU, CUDA and OpenSees timings](../../README.md#earthquake-benchmarks). Run `python3 benchmarks/seismic/refresh.py` to check their freshness. The [refresh procedure](SETUP.md#refresh-the-readme) measures paired builds, validates the outputs and updates the table and CPU/CUDA history graph. The [three-station stress test](ROWS.md#three-recorded-stations-with-widespread-yielding) exercises 96 yielding beam ends on a frame without rigid diaphragms. The [failure diagnostics](SETUP.md#validation-and-recovery) describe how to retrieve a rejected linear correction.

```sh
cargo test --release --locked --workspace
python3 -m unittest discover -s benchmarks/seismic
python3 benchmarks/seismic/measure.py --out runs/s1-single
python3 benchmarks/seismic/measure.py --out runs/s1-repeat --copies 11 --threads 8 --repeat 3
```

Follow the reproduction commands for [the four-process OpenSees sweep](PARALLEL.md#reproduce), [the three-station initial-stress study](INITIAL_STRESS.md#reproduce), [thread controls, elastic CPU solves and GPU pivots](PIVOTS.md#reproduce), [matched OpenSees timings and force evaluation](FORCES.md#reproduce), [Newton corrections and longer recorded motions](CORRECTIONS.md#reproduce), [GPU memory and worker limits](MEMORY.md#reproduce), [concurrent earthquake suites](SHARED.md#reproduce), [sparse CUDA timings and kernel traces](BLOCKS.md#reproduce) or [recorded-motion checks](ACTIVE_ROWS.md#reproduce). The ordinary Rust tests use [checked-in references](../../tests/reference/seismic) and require no Python. [The measurement script](measure.py) uses Python 3.10 or later and the release binary. It rotates the order of four CPU configurations and runs profiling separately. Each timed process must produce a complete result inventory, match the reporting grid and pass the per-channel checks. See the [local CPU measurements](MEASUREMENTS.md).

To regenerate the inputs and independent OpenSees outputs on Linux, use an isolated environment. The generator constructs OpenSees elements, transformations and load patterns directly from the fixtures. It reads no fast-fea results.

```sh
python3.12 -m venv .venv-seismic
.venv-seismic/bin/python -m pip install openseespy==3.8.0.0
.venv-seismic/bin/python benchmarks/seismic/cases.py
.venv-seismic/bin/python benchmarks/seismic/reference.py
git diff -- benchmarks/seismic tests/reference/seismic
```

OpenSees 3.8.0 uses elasticBeamColumn, PDelta, zeroLength with Steel01 and Rayleigh damping enabled, Transformation constraints, UmfPack, Newton and Newmark. The modal reference uses fullGenLapack for these small models. Review regenerated changes before accepting them. The tests check reactions, periods, mass participation, complete selected time series, plastic work, first yield, cutback rollback and single-worker versus concurrent behavior.
