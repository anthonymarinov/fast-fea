# Roadmap for GPU earthquake analysis

[Technical design](design.md) · [Research and project examples](../../research/seismic/README.md) · [OpenSees profiling experiment](../../research/seismic/PROBE.md)

**Status on 28 December 2026.** M1 through M3 pass the public CPU regression cases. CPU condensation and sparse CUDA pass OpenSees comparisons on [synthetic frames through 12,000 equations](../../benchmarks/seismic/BLOCKS.md). The [suite study](../../benchmarks/seismic/SHARED.md) checks four simultaneous records on the largest frame. The [GPU memory study](../../benchmarks/seismic/MEMORY.md) measures library overhead, admission limits and the cost of P–Δ assembly. The [active-row study](../../benchmarks/seismic/ACTIVE_ROWS.md) adds a recorded motion on an irregular five-story frame and time-step refinement. The [Newton correction study](../../benchmarks/seismic/CORRECTIONS.md) checks graph replay and extends the recorded-motion comparison to a 12-story frame with 48 hinges. The [force evaluation study](../../benchmarks/seismic/FORCES.md) compares fresh OpenSees processes with both Fast-FEA backends and checks simultaneous suites. The [thread and pivot study](../../benchmarks/seismic/PIVOTS.md) measures actual OpenSees CPU use and compares hybrid CUDA with a stronger CPU solver. The [startup study](../../benchmarks/seismic/SETUP.md) measures shared sparse analysis and the availability of equal-order factors across workers. The [row study](../../benchmarks/seismic/ROWS.md) measures full-equation checks and force evaluation and exercises 96 yielding hinges under three recordings. The [initial-stress study](../../benchmarks/seismic/INITIAL_STRESS.md) reduces the order and frequency of GPU factorizations and checks recovery after failed steps. The [README graphs](../../README.md#earthquake-benchmarks) track the CPU and CUDA build history and a [four-process OpenSees comparison across frame sizes](../../benchmarks/seismic/PARALLEL.md). The partner pilot target remains open. [Hybrid results](../../benchmarks/seismic/CUDA.md) · [Run S1](../../benchmarks/seismic/README.md) · [Inspect the measurements](../../benchmarks/seismic/MEASUREMENTS.md). Check off an item when its evidence is in the repository or a reproducible, approved private benchmark record. Milestones depend on results rather than calendar dates.

**First demonstration.** Run the same nonlinear 3D steel moment frame on CPU and CUDA under a pair of horizontal motions. Reproduce independent OpenSees histories, including the response after yielding and unloading.

**Pilot target.** Deliver a complete checked suite at least **3× faster** than a tuned parallel CPU workflow on each of two representative models. A 10× improvement is a stretch goal. Report the fastest verified CPU timing, including the elastic anchor where eligible. The earlier 3× result used a slower CPU configuration. Two representative project models and engineering review are still required.

## Current priorities

1. Investigate reversal behavior and the [shake-table acceleration bias](../../benchmarks/seismic/SHAKE_TABLE.md). On [92 additional tests](../../benchmarks/seismic/AXIAL.md), prescribed compression improved the overall peak median but worsened it on the 49 cyclic tests. Keep both experimental laws opt-in. Check restraint, shear span, local buckling and the mapping from chord rotation to hinge rotation before adding more parameters. The original nine tests and these six programs have been scored. Agree with a partner on new blind data and tolerances for peak moment, signed history, loop work and residual drift before further fitting. Require a coupled frame prediction under recorded base motion.
2. After [pairing hinge rotations](../../benchmarks/seismic/PAIRS.md), the largest measured CUDA stage on the deteriorating tower is solving and checking corrections. Isolate triangular solves and device transfers. Preserve the original-equation check, full Newton recovery and restart equivalence. Repeat the 11-event study at larger scale with cutbacks.
3. Map the crossover between direct sparse LU and reduced systems as yielding spreads. With initial stress, hybrid CUDA took 1.341 s against 1.494 s on CPU for the three-station frame. With modified Newton, CPU still won. Test stability under varying gravity and loading before considering any default change. Measure JSON parsing and validation separately and reduce the cost of checking every signed sample and hinge without weakening the gates.
4. Investigate the [intermittent CPU residual rejection](../../benchmarks/seismic/CORRECTIONS.md#cpu-repeatability) on the original LU path. The solver now [captures the rejected system](../../benchmarks/seismic/SETUP.md#validation-and-recovery) on terminal failure. Replay any recurrence independently and keep the rejection gate in place. Track the elastic CPU solver separately.
5. Test the admission estimate under competing device allocations. Measure allocator high-water marks and recovery when memory availability changes during a run. Compare batched backsolves where records have identical anchor matrices.

## Foundation

- [x] **Change 1 — one beam.** Add a shared, allocation-free 12-DOF elastic frame element and local basis construction under `crates/mechanics/src/structure/`. Test six rigid-body modes, axial extension, torsion, both bending axes, a rotated member and invalid geometry. Solve the six free tip equations for B0 with a small independent test solver.
- [x] **Change 2 — one model.** Read the B0 model and static load case through the proposed structural CLI. Compile IDs, restraints and the reduced sparse graph. Export signed tip motion and support reactions. Fail with the originating IDs on a mechanism, bad section or bad reference.
- [x] **Change 3 — one independent comparison.** Check in a small OpenSees reference generator, its exact inputs, solver version and compact expected results. Compare B0 and the portal case B1 without requiring OpenSees in the default Rust test suite. Select the production CPU sparse solver using the B1 and indefinite-system tests.

Start collecting anonymized run logs and example results from potential pilot teams alongside these changes. Record active equations, element mix, motions, retries, hardware, parallel slots, output volume and time spent preparing results. Build a read-only comparison of case inventories and reported demands while the solver is under development. No partner data is required to begin the public fixtures.

## Reference cases

Use these IDs consistently in tests, timing files and issue descriptions. Each case adds one main source of uncertainty.

| ID | Workload | Evidence to retain |
|---|---|---|
| B0 | One cantilever, then the same member with a single translational tip mass | Closed-form signed displacement, rotation, reactions and period, with an independent reference. |
| B1 | Fixed-base, single-bay plane portal embedded in 3D, then rotated in plan | Joint motion, end actions, support equilibrium, release and offset checks. Include a deliberately unstable variant. |
| D1 | Linear oscillator under a smooth pulse and free vibration, then a two-story system | Time-aligned response, period, convergence under step halving, work and energy. Include the zero-input case. |
| S1 | Three stories, two 6 m bays in each direction, 3.6 m story height, fixed bases, rigid floors, point masses, gravity and P–Δ | Begin elastic, then add bilinear rotational hinges at beam ends. Include symmetric and eccentric mass layouts, an elastic pulse, a yielding reversal and simultaneous unequal X/Y inputs. Track center and corner motion. |
| S2 | Larger steel frame with multiple records, a stiff connection and a case requiring cutbacks | Serial and concurrent agreement, restart, failure isolation, throughput and peak memory. Include a separately labeled intentional failure. |
| W1 | Semi-rigid floor and coupled concrete core with a transfer level | Compare elastic floor forces, coupling-beam rotations, wall strains, cyclic response and mesh refinement against independent references and relevant test data. |
| P1, P2 | Two representative partner-approved jobs, ideally a steel retrofit and a concrete tower | Frozen modeling assumptions, complete record inventory, existing workflow timing, reviewed discrepancies and an engineer's disposition. |

### B0 numerical specification

Use SI units. Place the fixed node at the origin and free node at `(3, 0, 0)`. Align local axes with global axes. Use Euler–Bernoulli bending and no self-weight, shear flexibility or geometric stiffness. Set `E = 200 GPa`, `G = 77 GPa`, `A = 0.020 m²`, `Iy = 6×10⁻⁵ m⁴`, `Iz = 8×10⁻⁵ m⁴` and `J = 4×10⁻⁵ m⁴`.

A tip load of +10,000 N along Y gives the following targets.

| Quantity | Expression | Expected value |
|---|---|---:|
| Tip displacement Y | `F L³ / (3 E Iz)` | +0.005625 m |
| Tip rotation Z | `F L² / (2 E Iz)` | +0.0028125 rad |
| Support force Y | `−F` | −10,000 N |
| Support moment Z | `−F L` | −30,000 N·m |

For the separate modal test, remove the tip load and assign 12,000 kg only to tip Y. Use zero member mass. The one finite period is `2π √(m L³ / (3 E Iz)) = 0.516216348859 s`. The static targets and period were cross-checked with OpenSees 3.8.0 while preparing this roadmap. The [beam tests](../../crates/mechanics/tests/structure.rs) and [CLI regression tests](../../tests/structure.rs) reproduce the targets.

## Delivery sequence

### M1 — Elastic CPU model

[Shared mechanics](../../crates/mechanics/src/structure/mod.rs) · [Sparse and dense checks](../../src/structure/linear.rs) · [OpenSees generator](../../benchmarks/seismic/reference.py) · [Frame tests](../../tests/structure.rs)

- [x] Complete the first three changes, add trusses and general 3D member orientation, and compare dense and sparse solutions on small cases.
- [x] Implement equal-DOF ties, rigid diaphragms, eccentric mass transformation and massless-DOF handling. Report periods, effective modal masses and reactions.
- [x] **Exit** when B0, B1 and the elastic modal subset of S1 pass. Demonstrate that rotating a model rotates its response and that an unstable frame produces an actionable diagnostic.

### M2 — Implicit earthquake response

[Implicit solver and cutback replay test](../../src/structure/history.rs) · [Geometric tangent check](../../src/structure/nonlinear.rs) · [D1 and S1 reference histories](../../tests/reference/seismic)

- [x] Add gravity snapshots, P–Δ contributions, damping, uniform two-component excitation, fixed-step Newmark and full Newton. Test signs, record scaling, time alignment and absolute floor acceleration.
- [x] Implement bounded step subdivision, trial rollback, per-step diagnostics, drift and energy checks. Make the reporting grid independent of rejected attempts.
- [x] **Exit** when D1 and elastic S1 meet the verification gates. Demonstrate unchanged gravity equilibrium under zero motion and reproduce a forced cutback with the same accepted substeps prescribed manually.

### M3 — Nonlinear steel frame on CPU

- [x] Add coincident-node rotational links and cyclic bilinear hinges. Freeze the [S1 model](../../benchmarks/seismic/s1-nonlinear.json) and [paired record](../../benchmarks/seismic/s1-nonlinear-suite.json) for both implementations.
- [x] Compare hinge loops, first yield, energy dissipation, floor accelerations, story shear, drift histories and selected joint motions with [OpenSees](../../tests/reference/seismic/s1-nonlinear.json). [Measure full and modified Newton](../../benchmarks/seismic/MEASUREMENTS.md).
- [x] Persist committed state, restart a failed run during unloading and verify residual drift over a defined measurement window. [Recovery guide](../../benchmarks/seismic/README.md#recover-a-long-analysis) · [Regression tests](../../tests/structure.rs)
- [x] **Exit** when nonlinear S1 passes, including a yielding reversal and a failed-step restart. Publish the CPU profile and numerical discrepancies. Establish a tuned CPU baseline with both full and modified Newton before optimizing GPU code.

### M4 — First verified CUDA frame

- [x] Use M3 phase timings to target factorization. [Run hybrid CUDA LU](../../src/structure/cuda.rs) and measure explicit buffers, transfers and status reads.
- [x] Reuse a pivoted factorization through [nonlinear row updates](../../src/structure/cuda/update.rs), compare the same method on CPU and verify the full-system retry.
- [x] Profile full-frame solves, [compare dense and sparse anchors](../../benchmarks/seismic/BACKSOLVE.md), and time the linear residual check separately. Exercise sparse rejection above the dense retry limit.
- [x] [Measure host force evaluation](../../benchmarks/seismic/FORCES.md#what-the-new-code-saves), fuse the compensated products and check ordinary and compensated results against full-pattern products. Compare whole-process timings with OpenSees and include full Newton controls.
- [x] [Check OpenSees thread use](../../benchmarks/seismic/PIVOTS.md), compare a CPU elastic anchor, and remove redundant GPU pivot transfers on short updates. Verify both sides of the dispatch boundary.
- [ ] Compare device-resident and hybrid paths. Measure total factor memory, driver overhead and synchronization.
- [x] Check S1 against OpenSees on CPU and hybrid CUDA, exercise pivoting and singularity and test rejection of an insufficient memory budget. [CUDA checks](../../src/structure/cuda.rs) · [Concurrent cases](../../tests/structure.rs)
- [ ] Test memory pressure from concurrent allocations and recovery on a constrained device.
- [x] **First demonstration** completed with recorded CPU, hybrid CUDA and independent reference checks on S1. [The original dense sweep](../../benchmarks/seismic/CUDA.md#original-dense-experiment) found no crossover through 984 equations.

### M5 — Suite throughput and reporting

- [x] Reuse a GPU workspace per worker, reset between motions, isolate failures and [replay an off-grid checkpoint](../../tests/structure.rs). Compare [eleven paired pulses](../../benchmarks/seismic/throughput.py) against independent histories at several worker counts.
- [x] Share immutable sparse plans across records with matching elastic operators. Check [longer independent pulse variants](../../benchmarks/seismic/results/backsolve-suite-long.json) and [sample total process GPU memory](../../benchmarks/seismic/memory.py).
- [x] Share immutable GPU operators and influence columns, clone matching gravity states, and overlap plan construction with gravity. Compare [four concurrent 12,000-equation motions](../../benchmarks/seismic/SHARED.md) with OpenSees and verify response equality across workers and builds.
- [x] [Limit concurrent GPU workers](../../benchmarks/seismic/MEMORY.md) using an optional solver memory budget. Verify single-record, four-motion and eleven-motion outputs and a queued suite with an intentional failure.
- [x] Run a [101,150-equation tower](../../benchmarks/seismic/TOWER.md) through a complete recorded pair. Compare a separate peak window with OpenSees and replay four distinct windows in reverse order under a two-worker GPU memory budget. Run eleven complete paired records on a smaller yielding frame against four independent CPU processes.
- [x] Run [device-side equilibrium and corrections](../../benchmarks/seismic/EQUILIBRIUM.md), repeat the full tower and all 11 frame motions and compare the original tangent checks, signed histories and work ledger.
- [x] Quantify [holdout errors against measurements](../../benchmarks/seismic/SHAKE_TABLE.md) for 12 lab earthquake runs and three cyclic steel-column replays. Physical qualification remains open.
- [ ] Repeat on the partner's project suite with reviewed strength, damping, mass and hazard assumptions. Include full-duration reference checks on the large model and realistic concurrent model revisions. Measure the error from step size separately from differences between solvers.
- [ ] Add checkpoint recovery, per-record status, governing case and time, model revision comparisons and reproducible performance logs. Test shuffled order, duplicated inputs, partial failure and a restored process.
- [ ] **Exit** when S2 results match independent serial runs, intentional failures stay visible and contention and slow records are included in elapsed time. Publish the benchmark under the protocol below.

### M6 — Partner models and concrete buildings

- [ ] For a steel retrofit, add required column axial–biaxial interaction, panel zones, calibrated cyclic degradation, fiber sections and viscous devices. Verify each against component data before enabling it in a pilot.
- [ ] For a concrete tower, add an elastic membrane/shell formulation, semi-rigid floors, concrete and steel fibers, wall macroelements and coupling beams. Test shell patch behavior, locking, mesh sensitivity, wall shear–flexure interaction and cyclic pinching. Add layered nonlinear shells when a documented load path or failure mode requires them.
- [ ] **Exit** when the supported partner models pass component and building checks. If a concrete-core partner is available first, begin the CPU work for W1 after M2 and profile those elements before deciding CUDA priorities. Keep S1 as the small regression case.

### M7 — Shadow pilot

- [ ] Compare a versioned subset of ETABS or Perform3D exports with the structural input. Produce a mapping report for units, axes, releases, masses, damping, nonlinear laws and unsupported data. Review licensing before distributing any embedded solver or adapter.
- [ ] Run P1 and P2 alongside the firm's existing workflow. Time the full revision cycle and record manual interventions, computing cost, reviewer questions and unresolved discrepancies.
- [ ] **Exit** when the engineering review passes and both models meet the 3× target. Record whether each team would pay for the measured turnaround. If reporting saves more time than simulation, prioritize the results workflow. If CPU already meets the deadline, seek a workload with greater computational demand before expanding GPU development.

## Verification and performance gates

### Numerical checks

The following are initial regression targets for controlled fixtures. They have no code-compliance meaning. Freeze channel scales, absolute floors, tolerances and expected statuses in the case manifest before evaluating a candidate. Change them only with a documented numerical justification.

| Check | Proposed gate |
|---|---|
| B0 static and period | Relative error ≤ 10⁻⁹ on the nonzero targets. Check expected zeros against a dimensionally appropriate absolute tolerance. |
| Elements and constraints | Confirm virtual work, symmetry where expected, rigid modes, force and moment balance and directional derivatives away from yield corners. Check one-sided behavior at transitions. |
| D1 | On a smooth problem, show second-order time convergence over three step sizes in the asymptotic range. Check free-vibration energy and forced work balance independently. |
| Matching S1 formulations | For each selected channel on a common grid, target normalized history error ≤ 10⁻⁴ and peak-magnitude error ≤ 0.1%. Also compare signed extrema, time of occurrence, residual drift and first-yield sequence with declared tolerances. |
| Matched CPU/CUDA S1 | On the same accepted step grid, target normalized history error ≤ 10⁻⁶ for stable cases. Test adaptive runs separately on shared output times. Investigate every unexplained status change. |
| Physical and partner validation | Compare component loops with measured behavior, perform mesh and time refinement, review outliers and resolve changes to engineering decisions with the responsible engineer. Preserve failed records. |

Use `‖candidate − reference‖₂ / max(‖reference‖₂, √N × absolute_floor)` per channel for N aligned samples. Set the floor in that channel's units. Compare near-zero residuals directly with absolute tolerances. Never average a failed channel or record into a passing suite. Separate numerical agreement, physical validation and acceptance by an engineer.

### Benchmark protocol

1. Freeze the model, records, intensity, preprocessing, gravity state, damping, output channels, tolerances, retry rules and comparison script. Keep a small public regression case in version control. Store large runs in the ignored `runs/` tree.
2. Compare a single CPU job, tuned concurrent CPU jobs, CUDA and the partner's actual process. Budget CPU cores across workers and math libraries to avoid oversubscription. Use the fastest correct CPU configuration for the headline ratio. Identify any hybrid run or fallback.
3. Measure elapsed time from loading the frozen inputs through writing and verifying the complete result package. Include startup, gravity, transfers, retries, output and automated checks. Record human preparation, queue delays and review separately. Keep cold and warm results separate.
4. Rotate run order and collect at least three complete timed repetitions per configuration. Publish samples, median and range, slowest motion, throughput, memory high-water marks, host/device bytes, solver calls, iterations, cutbacks, failures, versions and hardware. Use separate profiling runs.
5. Compute `speedup = median checked CPU suite time / median checked candidate suite time` on each model. A missing, invalid or unexplained failed case disqualifies a performance claim. Time deliberate failure tests separately. Report single-record latency alongside suite throughput.

### When performance falls short

| Observation | Experiment before adding complexity |
|---|---|
| Most time is in constitutive updates | Batch identical laws, separate costly branches and measure state traffic and divergence. |
| Linear floors dominate | Cache eligible elastic operators and measure assembly savings. Recheck diaphragm and transfer forces before any discretization change. |
| Sparse factors dominate time or memory | Compare orderings, symbolic reuse, controlled tangent reuse and direct versus preconditioned solves. Track fill and true residuals. |
| Small cases underuse the GPU | Batch independent records and compare with concurrent CPU jobs. Account for per-case memory and startup. |
| A few motions finish very late | Inspect cutbacks and diagnostic histories. Schedule long records early and isolate difficult cases without changing their accuracy criteria. |
| Extraction and review dominate | Automate result verification, concurrent force recovery and revision comparisons. Measure engineer hours saved. |

Keep the [existing CPU and CUDA test suites](../../README.md#test-accuracy) passing throughout. Add a link to the evidence beside each completed milestone and record the next unresolved bottleneck here.
