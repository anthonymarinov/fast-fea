# OpenSees CPU profiling experiment

[Research report](README.md) · [Model and driver](frame_probe.py) · [Stack and timing summary code](summarize.py) · [Measured samples](measurements.json)

**Question.** How does the breakdown of work change as a floor mesh becomes denser? On an unchanged mesh, does reducing matrix refactorizations help? This experiment isolates a small reproducible workload. It provides no evidence of GPU speedup, commercial solver performance or building safety.

## Setup

- Measured on 17 December 2026 on a Ryzen 7 3700X running Linux x86-64. One process at a time on logical CPU 3, one math-library thread. Python 3.12.12, OpenSeesPy and openseespylinux 3.8.0.0, OpenSees 3.8.0. Three fresh unprofiled processes per timing. The Newton series was collected first. The small sample and separate timing series limit comparisons.
- Synthetic five-story 3D frame with 3 × 3 bays, 6 m spans, 3.6 m story height and fixed bases. It has 80 displacement-based columns with P–Δ transformations, 4 Lobatto points per column and 96 Steel02 fibers at each section. Beam segments and MITC4 floor shells are elastic. The coarse floor has one shell per bay and the finer floor has nine. Shell density is zero. Nodal masses carry the full 850 kg/m² floor mass and corresponding gravity loads. Refinement also subdivides the beams and changes the positions of the lumped masses.
- Ten static gravity increments, constant gravity thereafter, initial-stiffness plus mass Rayleigh damping, two simultaneous, deterministic horizontal acceleration pulses and one second of nominal free decay. This is a synthetic excitation, with no site selection or scaling. The 400 transient increments are each 0.015 s. Both algorithms use average-acceleration Newmark, UMFPACK, RCM numbering and the same absolute displacement-increment test with a 25-iteration limit. A failed step terminates the run.
- The wall timer covers only the transient loop, including Python calls, iteration counts and two response queries. It excludes interpreter startup, model creation, gravity, printing and teardown. The 12 timed runs completed. Peak strain at one base fiber exceeded the nominal yield strain of 0.001725 on both meshes. Repeats within each mesh and algorithm produced identical iteration counts and identical recorded peak values.

## Same mesh, different nonlinear algorithm

| Floor mesh per bay | Algorithm | Total iterations | Median loop, s | Range, s | Peak roof x, m | Peak base fiber strain |
|---|---|---:|---:|---:|---:|---:|
| 1 × 1 | Newton | 1,497 | 20.92 | 20.85–21.05 | 0.126888 | 0.009041 |
| 1 × 1 | Modified Newton | 1,867 | 19.87 | 19.74–19.93 | 0.126888 | 0.009041 |
| 3 × 3 | Newton | 1,562 | 91.92 | 91.29–93.04 | 0.269283 | 0.010212 |
| 3 × 3 | Modified Newton | 2,143 | 81.02 | 80.98–81.08 | 0.269283 | 0.010212 |

[Modified Newton](https://opensees.github.io/OpenSeesDocumentation/user/manual/analysis/algorithm/ModifiedNewton.html) reuses a tangent within each step. In the larger case the wall time fell 11.85% while the iteration count rose 37.2%. In the smaller case the time fell 5.02%. The maximum relative change across the two peak magnitudes and both same-mesh comparisons was below 5 × 10⁻¹⁰, using Newton as the reference. These are the maximum absolute relative-to-ground x displacement of one roof corner and maximum absolute axial strain of one base-column fiber. Full histories, local equilibrium, damage and energy balance remain unverified. The cross-mesh roof difference is large. Neither mesh is calibrated or shown to be converged.

## Reading the native samples

One separate full-Newton profile per mesh used py-spy 0.4.4 at a target rate of 100 Hz with native stacks. Out of 2,286 and 10,413 collected samples, 2,221 and 10,290 respectively included `DirectIntegrationAnalysis::analyze`. Those retained samples are the denominators in the [report](README.md). Counts include time spent inside callees. The summary checks for double classification.

| Stack contains | 1 × 1 | 3 × 3 |
|---|---:|---:|
| `FiberSection3d::setTrialSectionDeformation` | 711 | 837 |
| `ShellMITC4::formResidAndTangent` | 476 | 4,213 |
| `UmfpackGenLinSolver::solve` | 515 | 3,370 |
| `UmfpackGenLinSOE::addA` | 109 | 595 |
| Other retained stacks | 410 | 1,275 |

These are statistical estimates of where execution was observed. A named routine covers a subset of all work involving that element type. The shell routine can do work even in the elastic range. The solve routine includes numerical factorization and substitution. Other work includes damping, transformations, state commit and convergence checks. Sampling overhead, symbol resolution and shared host activity may affect the estimates. Only the aggregate counts and the unprofiled timing and output samples are retained.

For a measured fraction *f* and assumed speedup *s* of that fraction, Amdahl's law gives `1 / (1 − f + f/s)` with everything else fixed and no new overhead. Substituting the solve fractions at *s* = 10 gives 1.26× and 1.42× for the sampled analysis. A new solver can change iteration counts, memory traffic and other costs.

## Reproduce

Run from this directory on Linux with a compatible CPU affinity, Python environment and native profiling support. Change the CPU number if necessary. The model runs independently of the Rust project. [OpenSeesPy licensing](https://openseespydoc.readthedocs.io/en/latest/) covers research and internal use separately from redistribution.

```bash
set -eu
work=$(mktemp -d)
python3.12 -m venv "$work/env"
python_bin="$work/env/bin/python"
"$python_bin" -m pip install openseespy==3.8.0.0 openseespylinux==3.8.0.0 py-spy==0.4.4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for d in 1 3; do
  "$work/env/bin/py-spy" record --rate 100 --native --format raw --output "$work/frame$d.raw" \
    -- taskset -c 3 "$python_bin" frame_probe.py "$d"
done

for method in Newton ModifiedNewton; do
  for d in 1 3 3 1 1 3; do
    taskset -c 3 "$python_bin" frame_probe.py "$d" --algorithm "$method" >> "$work/runs.jsonl"
  done
done
"$python_bin" summarize.py "$work" > "$work/measurements.json"
cat "$work/measurements.json"
```
