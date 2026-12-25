# Nonlinear earthquake analysis for fast-fea

**Design and implementation status · 17 December 2026**

The [CPU prototype](../../benchmarks/seismic/README.md) supports static and modal cases for elastic frames and implicit nonlinear histories for the S1 subset. [CPU measurements](../../benchmarks/seismic/MEASUREMENTS.md) identify factorization as the largest timed phase on S1. The [restart implementation](../../benchmarks/seismic/README.md#recover-a-long-analysis) restores accepted substeps. The [hybrid CUDA experiment](../../benchmarks/seismic/CUDA.md) covers 102 to 7,392 equations and an eleven-motion suite. Partner validation remains open. The sections below describe the target design.

[Implementation roadmap](roadmap.md) · [Industry research](../../research/seismic/README.md) · [Local CPU profiles](../../research/seismic/PROBE.md)

## Decision

Build a workstation solver for **suites of nonlinear building response histories**. Keep the current solid mechanics commands and benchmarks working. Develop the structural model, implicit integrator and independent checks on CPU first. Move the measured bottlenecks to CUDA and schedule independent motions across the available hardware.

The first complete demonstration is a three-dimensional steel moment frame with gravity, P–Δ effects, cyclic beam hinges and simultaneous horizontal ground motions. The same input must run on CPU and CUDA, produce traceable results and agree with an independently constructed OpenSees model. The [reference cases](roadmap.md#reference-cases) define what counts as the same problem.

The first user is an engineer repeating analyses after a design change. They need to know which story, member, motion and time control the design, which runs failed, and what changed since the previous model. The first deployment runs alongside their existing analysis. Independent engineering validation and project review remain necessary before design use.

### Boundaries

- Start with fixed supports under uniform base excitation, small joint rotations, explicit mass and gravity inputs, and a documented subset of member laws.
- Keep the existing explicit integrator available for solid dynamics. In a building model, short local periods can force very small explicit steps over a long earthquake. Use implicit integration for this workload and check time-step accuracy independently. [NIST nonlinear analysis guidelines, §5.2](https://nvlpubs.nist.gov/nistpubs/gcr/2017/NIST.GCR.17-917-46v1.pdf#page=86)
- Defer complete ETABS or Perform3D translation, design-code checks, automated collapse classification, soil domains, contact, fracture, multi-support excitation and a modeling GUI. Unsupported features must fail validation with object IDs. A future importer must report every conversion and omission.

## Repository architecture

The current [Grid and element code](../../crates/mechanics/src/lib.rs) generates tetrahedra from lattice indices. The [static controller](../../src/solver.rs) assumes block-Jacobi PCG, a specimen-specific residual scale and a positive element Jacobian. The [transient controller](../../src/transient.rs) advances lumped masses explicitly. Preserve those assumptions within the solids path.

| Proposed location | Responsibility |
|---|---|
| `src/main.rs` and `src/structure/mod.rs` | Dispatch a structural input before cube-specific checks. Keep static and explicit defaults and JSON output backward compatible. |
| `src/structure/model.rs` | Parse and validate versioned data, normalize units, compile constraints, number equations and plan sparse assembly. |
| `crates/mechanics/src/structure/` | Share allocation-free FP64 element, transformation, section and material functions between host and device. Use fixed layouts with explicit validity checks at the device boundary. |
| `src/structure/history.rs`, `nonlinear.rs`, `modal.rs` and `linear.rs` | Own gravity, modal and response-history procedures, step acceptance, retries and the sparse solver interface. Keep the reference CPU implementation usable without CUDA. |
| `src/structure/cpu.rs`, `cuda.rs` and `kernels/src/structure.rs` | Implement element batches, assembly and vector operations. Follow the [current CUDA wrapper](../../src/gpu.rs) and [PTX build](../../build.rs). Keep external solver handles on the host. |
| `src/structure/suite.rs` and `results.rs` | Schedule records, track resource limits, checkpoint accepted states and write per-record results and the suite manifest. |
| `tests/structure.rs` and `benchmarks/seismic/` | Use an integration-test entry point in `tests/`, checked-in small reference fixtures, regeneration scripts and a separate suite benchmark. |

### User interface

Both commands accept [version 1 inputs](../../benchmarks/seismic/README.md#version-1-input). The CUDA command requires a CUDA-enabled build and a history-only suite. The default uses pivoted LU with nonlinear row updates where eligible. Choose `linear_solver: "sparse"` inside each history input for a blocked elastic factor on CUDA.

```sh
fast-fea --analysis structure --model frame.json --suite suite.json --backend cpu --out runs/frame-cpu
fast-fea --analysis structure --model frame.json --suite suite.json --backend cuda --out runs/frame-gpu
```

The model describes the building. The suite selects analyses and records. A static or modal case needs no accelerogram. Use a fresh output directory for each attempt. A one-line JSON summary on stdout identifies the manifest and overall status. Diagnostics go to stderr. Incomplete or invalid suites exit unsuccessfully and retain partial results.

| Input | Required information |
|---|---|
| Model | Schema version, explicit units, stable IDs, joint coordinates, restraints, local axes, connectivity, sections, material parameters, links, offsets, constraints, floor elevations, mass and gravity loads. |
| Record pair | Unique ID, two synchronized arrays or file references with content hashes, sample interval, units, scale factors, orientation, start time, end treatment and free-decay duration. |
| Case | Model variant, gravity case, damping definition, record ID if dynamic, integration and convergence settings, permitted fallback, requested channels, reporting grid and residual-drift window. |
| Suite | Ordered case IDs, expected output inventory, concurrency and memory limits, reference identifiers and comparison tolerances. |

Normalize to metres, newtons, kilograms, seconds and radians. Preserve original units and conversion factors. Convert acceleration in g exactly once with a recorded factor. Reject unknown schema versions, nonfinite values, inconsistent lengths, ambiguous axes, duplicate IDs, unsupported constraints and missing requested outputs before scheduling.

## Model compilation and state

1. **Map joints to equations.** Use right-handed global axes with Z up and joint order `ux, uy, uz, rx, ry, rz`. Define local x from the first node to the second. Project the supplied local y reference into its normal plane and compute local z by the right-hand rule. Reject zero-length beams, collinear references and contradictory restraints. Zero-length links have explicit axes.
2. **Eliminate constraints.** For fixed supports and time-independent ties, build the map `u = T q` from independent to physical relative coordinates. Reduce forces with `Tᵀ` and matrices with `Tᵀ A T`. Compute support reactions from full residuals before elimination. For a rigid floor, use `ux = ux₀ − Δy rz₀`, `uy = uy₀ + Δx rz₀` and `rz = rz₀`. Leave vertical displacement and bending rotations independent. Transform the original masses to preserve eccentricity and rotational inertia. Reject cycles and unconnected active DOFs. [Rigid diaphragm convention](https://opensees.github.io/OpenSeesDocumentation/user/manual/model/mp_constraint/rigidDiaphragm.html)
3. **Compile connectivity once.** Group elements by formulation and integration layout, precompute reduced scatter locations and store a scalar compressed sparse graph (compressed columns for the CPU LU solver). Constraint elimination can break six-by-six blocks. Check index widths and buffer sizes before allocation. Retain reverse maps to original object IDs. Cache the linear elastic contribution only where orientation and stiffness remain constant.
4. **Separate shared and private data.** Geometry, graph, immutable properties and compatible gravity snapshots can be shared. Each motion owns its kinematics, committed and trial component histories, matrix values, numeric factors, time controller and output accumulators. A property variant that changes equilibrium requires a fresh gravity solution. Never start one motion from the last state of another.

### Member behavior

Begin with prismatic 3D Euler–Bernoulli members with axial, torsional and two bending responses. Verify transformations, offsets and releases individually. Add a truss, then P–Δ geometry including gravity framing. Document the limits of small-rotation member kinematics and check member subdivision where local curvature matters. [OpenSees P–Δ reference](https://opensees.github.io/OpenSeesDocumentation/user/manual/model/geomTransf/PDelta.html)

Represent a beam-end hinge by a rotational spring between coincident nodes. Tie the remaining directions. Specify yield moment, initial rotational stiffness and post-yield stiffness ratio for a bilinear kinematic-hardening law. Match combined elastic member and spring flexibility in the reference. Avoid counting a release, a flexible end and the same hinge twice. [OpenSees zero-length convention](https://opensees.github.io/OpenSeesDocumentation/user/manual/model/elements/zeroLength.html)

Every stateful component evaluates a trial deformation and rate from the **last committed** history. Return resisting forces, displacement and rate derivatives, candidate history, energy increments and status. Repeated evaluations with the same inputs must be idempotent. Test reversals, yield crossings, rejected steps and restart before adding degrading hinges, panel zones, dampers or fiber sections.

## Analysis sequence

### Initial conditions and loading

Apply gravity incrementally and check equilibrium. Save displacements, component histories, axial forces, gravity loads and the selected reference stiffness. Keep gravity applied during shaking. Report elastic and gravity-state modal properties separately. Handle massless rotations through equilibrium and appropriate modal reduction. Do not add fictitious mass to hide a mechanism.

For the first dynamic cases, use zero initial relative velocity and records starting at zero acceleration. For more general starts solve consistent initial acceleration on the inertial subspace and enforce the algebraic equations. Reject unsupported starts explicitly. Rotate and scale both horizontal components into global axes before integration. Interpolate linearly at the actual trial time, including cutbacks. Land on required input and output times. Extend with zeros only when specified.

### Implicit step

Use displacement-based Newmark average acceleration, `β = 1/4` and `γ = 1/2`, with full Newton as the reference. Let `u, v, a` be physical response relative to the ground, `R` the direction matrix for base translations, `a_g` ground acceleration, `p` external loads including gravity and `z_n` committed history. Start with zero damping or explicitly specified Rayleigh coefficients `C = α M + η K_ref`. Identify the reference stiffness and which components contribute. Keep explicit device forces separate from linear damping.

```text
r      = Tᵀ [p − M R a_g − M a − C v − f_int(u, v, z_n)]
K_eff  = Tᵀ [K_t + γ/(β h) (C + D_t) + M/(β h²)] T
K_eff Δq = r
```

Here `h` is the attempted step, `K_t` includes the geometric contribution, and `D_t` is the derivative of internal force with respect to velocity. Update relative velocity and acceleration consistently with each displacement correction. [Newmark equations](https://opensees.github.io/OpenSeesDocumentation/user/manual/analysis/integrator/Newmark.html) · [Uniform excitation](https://opensees.github.io/OpenSeesDocumentation/user/manual/model/pattern/uniformExcitationPattern.html)

```text
restore the case's gravity snapshot
for each required time boundary:
    while accepted time is short of the boundary:
        choose h, clipped to the boundary
        predict displacement and velocity from the last accepted state
        loop:
            rebuild trial response from committed state
            evaluate residual, correction criteria and component status
            if equilibrated, accept this trial and leave the iteration loop
            if correction limit reached or trial invalid, reject this attempt
            assemble effective tangent, solve and update the trial
        if accepted:
            commit histories and kinematics together
            advance time, integrate work, update extrema and emit due samples
        otherwise:
            record diagnostics and discard the entire trial
            retry with a smaller h or terminate at the declared limits
```

Check translational forces, moments, displacements and rotations with separate absolute and relative scales. A small correction alone cannot establish equilibrium. Recheck the residual after the final permitted correction. Reject nonfinite states immediately. Bound iterations, retries and minimum step. Log each cutback, failed factorization and fallback. Keep failed attempts out of energy, extrema and history accumulators. Never relax tolerances silently. Nonconvergence alone does not establish collapse.

### Sparse linear algebra

Split graph analysis and ordering, numerical factorization, solve, and residual verification. Start with a small dense pivoted test oracle and a CPU sparse direct solver supporting pivoting. Compare candidates on indefinite and singular cases, fill, memory, licensing and deployment before selecting a library. Use PCG only when symmetry and positive definiteness are justified.

Reuse symbolic analysis while the graph and solver requirements agree. Reuse numerical factors only for an identical effective operator or a deliberately frozen tangent under a named modified-Newton strategy. A step-size change changes inertia and damping coefficients. Two motions can yield differently even at the same time. Monitor stagnation, refresh a frozen tangent when needed and record the change.

## CUDA and suite execution

The [hybrid implementation](../../src/structure/cuda.rs) defaults to a dense, pivoted GPU factorization of the first tangent at each new step size. An explicit [sparse path](../../src/structure/cuda/blocks.rs) factors the symmetric elastic operator on CPU and applies its triangular factors in blocks on GPU. Both use a [pivoted row update](../../src/structure/cuda/update.rs) for the nonsymmetric contributions of geometric stiffness and hinges. The host verifies every correction against the original sparse tangent. [CPU condensation](../../src/structure/condensed.rs) uses sparse pivoted LU for the anchor.

For sparse CUDA above 16,384 equations, the [device equilibrium path](../../benchmarks/seismic/CUDA.md#dynamic-equilibrium-on-large-frames) retains the dynamic iterate between verified corrections. Gravity, step acceptance, full tangent assembly and the energy ledger remain on the host. A device reduction returns the worst equilibrium errors and preserves the lowest equation index on ties. At fixed step size the sparse solve can reuse the residual on the same stream. The host still checks the full correction with its original matrix. The [shake-table comparison](../../benchmarks/seismic/SHAKE_TABLE.md) and [held-out column replays](../../benchmarks/seismic/CYCLIC.md) distinguish solver verification from predictive accuracy. The optional hinge multiplier reduces both stiffness and strength. Its exact tangent can be negative during active softening. Preserve signed tangents and check loss of stability when extending this law.

Each CUDA worker owns one stream and all mutable device buffers. A new record or checkpoint restore invalidates nonlinear factors and influence columns. A suite can share two immutable CPU plans, one for gravity and one for a matching dynamic operator. The [measurements](../../benchmarks/seismic/BACKSOLVE.md) distinguish process startup, setup, solves, residual checks and suite throughput.

The [profiling experiment](../../research/seismic/PROBE.md) found that a fiber update led on one mesh and shell evaluation led on another. Profile the target frame and a shell-heavy case separately before choosing what to port.

- **Within a record**, keep FP64 trial and committed arrays, element forces, assembly data and solver vectors on device where feasible. Use contiguous arrays by element family. Start with a deterministic gather or segmented reduction for shared equations. Test faster scatter implementations against it. Transfer convergence scalars and requested results. Count synchronizations and transferred bytes.
- **Across records**, group compatible graphs, advance each record on its own step schedule and refill capacity as records finish. Estimate resident model bytes plus private history, factor, workspace and output bytes per active case. Limit concurrency using measured peak allocation and available device memory. A single case that cannot fit must be reported or run under an explicit CPU fallback policy.
- **At the solver boundary**, benchmark sparse GPU direct solves, including [cuDSS](https://docs.nvidia.com/cuda/cudss/latest/index.html), against tuned CPU direct and suitable iterative methods. Keep graph reuse distinct from solving several right-hand sides with one matrix. Record backend and fallback per case. Compare a hybrid path including all copies before accepting it.
- **Across failures**, checkpoint only committed states. Include model, record and configuration hashes, solver version, current time and next step, component histories, accumulated work, extrema and output cursor. Rebuild transient caches on restart. Verify that resume neither omits nor duplicates a sample.

## Results and review

The manifest must account for every requested case, including invalid inputs, unconverged runs, exhausted memory and cancelled work. For a failure retain the last accepted time, attempted step, iteration history, largest residual location and available component diagnostics. A partial set may be inspected but cannot be marked complete.

For each successful record retain signed histories on the agreed grid and online extrema over **every accepted step**. Identify the record, time, floor, location, component and direction behind each extreme. Preserve simultaneous force sets for interaction checks. Derive story drift from displacement differences at corresponding plan points divided by story height. Store residual drift with its measurement window. Recover absolute floor acceleration as `a + R a_g`. Include base reactions, story shears, hinge rotations, device forces when present, and an energy ledger for external work, kinetic and stored energy, damping and hysteretic dissipation.

Store hashes, unit conversions, solver settings, versions, hardware, wall time and phase timings. Compare against independently generated histories, then check extracted demands separately. Archive the exact model and settings needed to reproduce an outlier. Keep private partner inputs and restricted motions outside version control. The [roadmap](roadmap.md#verification-and-performance-gates) defines the release evidence.
