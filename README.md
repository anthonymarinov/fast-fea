<img src="assets/icon.svg" width="64" height="64" alt="">

# fast-fea

A Rust prototype for quasi-static, finite-strain solid mechanics. The CPU backend uses Rayon. The NVIDIA backend compiles Rust kernels to PTX and keeps the nonlinear state, stiffness, and Krylov vectors on the GPU. Both use FP64 and the same element and constitutive code.

[Measured benchmarks](benchmarks/RESULTS.md) · [Benchmark runner](benchmarks/run.py) · [Assembly and material model](crates/mechanics/src/lib.rs)

## Run a solve

A CPU build needs stable Rust and Cargo.

```sh
cargo build --release --locked
target/release/fast-fea --backend cpu --threads 8 --case compression --n 28 --load 0.16
```

For CUDA, install the device compiler components once. The host program still builds with stable Rust. The build embeds the generated PTX in the executable. The NVIDIA driver compiles it for the installed device. The build tested here produced PTX 7.0 targeting SM 7.0 and ran on an SM 12.0 GPU. Set `FEA_NIGHTLY` to select an installed, dated nightly for repeatable builds. [Rust NVPTX target documentation](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html)

```sh
rustup toolchain install nightly --profile minimal --component llvm-tools --component llvm-bitcode-linker --target nvptx64-nvidia-cuda
cargo build --release --locked --features cuda
target/release/fast-fea --backend cuda --case twist --n 32 --load 0.55 --steps 2 --field twist.txt
```

Each solve prints JSON with strain energy, support reactions, torque about the current end-face centerline, minimum element Jacobian, free residual norm, iteration counts, and setup and solve times. The optional field file has one whitespace-separated displacement triple per node, with zero-based row index `ix + (n+1)*(iy + (n+1)*iz)`. Coordinates in the reference configuration are `(ix,iy,iz)/n`. The process exits with an error on failed convergence. Use `--help` for solver controls.

## Mechanics and parallel implementation

The unit cube has six linear tetrahedra per grid cell and three displacement degrees of freedom per node. The constitutive law uses the deformation gradient $F$, volume ratio $J=\det F>0$, shear modulus $\mu$, and bulk modulus $K$. The strain energy per unit reference volume is

$$
W(F)=\frac{\mu}{2}\left(J^{-2/3}F:F-3\right)+\frac{K}{2}(J-1)^2.
$$

The code evaluates the first Piola stress and its consistent tangent analytically. Both are constant within a P1 tetrahedron. The CalculiX reference uses C3D4 elements with neo-Hookean parameters $C_{10}=\mu/2$ and $D_1=2/K$. NGSolve differentiates the energy independently. [CalculiX hyperelastic definitions](https://github.com/calculix/cae/blob/master/doc/HYPERELASTIC.html) · [NGSolve nonlinear elasticity](https://docu.ngsolve.org/latest/i-tutorials/wta/elasticity.html)

- **Assembly.** Each worker owns a node and gathers its incident element contributions. Lattice coordinates determine connectivity. The symmetric tangent stores eight 3×3 blocks per node, comprising the diagonal and seven forward neighbors. Transposes supply the other seven neighbors. Assembly uses ordinary writes, and each matrix-vector product reads a fixed stencil.
- **Memory layout.** The CPU stores blocks together by nodal row. The GPU stores each block coefficient contiguously across nodes for coalesced reads. The Newton and PCG controllers share stopping and acceptance rules. CUDA kernels perform element updates, assembly, stencil products, preconditioning, vector updates, and reductions. During iterations only convergence and step-length scalars cross back to the host. CPU reductions can accumulate in different orders as work is scheduled. The parity tests check numerical tolerances.
- **Nonlinear solve.** Prescribed Cartesian displacements advance in equal increments. Newton corrections use block-Jacobi PCG on free degrees of freedom. Backtracking checks both the residual decrease and the positivity of every element Jacobian. The free-force stopping threshold is `tol * mu / n` for this nondimensional unit specimen. The PCG stopping threshold is relative to the initial preconditioned residual norm.
- **Cases.** Compression shortens the cube between two bonded ends. Twist rotates the right end about the x axis and holds the left end fixed. Both have traction-free lateral faces. The load path for twist linearly ramps the final end displacements. Two additional all-face Dirichlet cases test simple shear and a manufactured quadratic displacement with its consistent body force.

This prototype targets homogeneous compressible material, structured cube meshes, and stable equilibrium paths. Arbitrary mesh import, contact, history-dependent materials, mixed elements for near-incompressibility, and continuation through buckling would require additional formulations. PCG can exit on an indefinite tangent. The CPU working arrays take approximately 184 bytes per tetrahedron plus 840 bytes per node, before output buffers. CUDA adds reduction scratch storage.

## Test accuracy

```sh
cargo test --release --locked --workspace
cargo test --release --locked --workspace --features cuda
```

The fast suite checks each of the following.

- The material response under uniform dilation and superposed rigid rotation.
- Every stress component against the energy derivative and each tangent component against a centered stress derivative.
- The assembled global stiffness action and internal work against finite differences of forces and energy.
- Every nodal displacement, the resultant end force, and total energy on two small NGSolve reference specimens. These checked-in fields run in the ordinary Rust test suite. Regenerate them with `.venv/bin/python benchmarks/reference_fixture.py`.
- A finite simple-shear patch, zero loading, support equilibrium, load-step independence, CPU thread-count agreement, and full-field CPU/CUDA agreement.
- Newton backtracking under 45% compression, invalid Jacobians, and forced Newton and PCG iteration-limit failures.
- The manufactured field $u=(0,A x^2,0)$ with body force $b=(8\mu A^2 x/3,-2\mu A,0)$. Refinement from 4 to 8 to 16 cells per side must recover second-order displacement and first-order gradient convergence. A non-equilibrium interior predictor exercises the solver. The test integrates the squared errors over the tetrahedra.

The external benchmarks use a tighter nonlinear tolerance of 1e-11 to resolve differences in the resultant support force. The runner also recomputes Jacobians, energy, internal forces, and torque directly from the exported displacements with NumPy. It checks boundary values, free equilibrium, reaction forces, and full-field errors before recording a timing sample.

## Run the benchmarks

Use a Linux host and a release binary. The external comparisons use CalculiX `ccx` and a Python environment with NGSolve. On this workstation the prepared CalculiX executable is available as `.tools/ccx-run`. On another machine pass the path to a local `ccx` or put it on `PATH`. The measurements used the Debian 2.23-1 amd64 CalculiX build. The Python dependencies are pinned. [Debian CalculiX package archive](https://deb.debian.org/debian/pool/main/c/calculix-ccx/)

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r benchmarks/requirements.txt
.venv/bin/python -m unittest discover -s benchmarks -p 'test_*.py'
# Quick cross-solver check
.venv/bin/python benchmarks/run.py --ccx .tools/ccx-run --n 5 --repeats 1 --out runs/smoke.json
# Production cases with iterative references
.venv/bin/python benchmarks/run.py --ccx .tools/ccx-run --solvers cpu,cuda,ngsolve-cg,calculix-cg,cpu1 --threads 8 --cpus 0,1,2,3,4,5,6,7 --out runs/iterative.json
# Direct reference solvers
.venv/bin/python benchmarks/run.py --ccx .tools/ccx-run --solvers cpu,cuda,ngsolve,calculix,cpu1 --out runs/direct.json
# Million-element CPU and GPU stress case
.venv/bin/python benchmarks/run.py --cases twist --n 56 --solvers cpu,cuda --out runs/stress.json
# Single independent solve per reference engine on the same million-element mesh
.venv/bin/python benchmarks/run.py --ccx .tools/ccx-run --cases twist --n 56 --repeats 1 --solvers cpu,ngsolve-cg,calculix-cg --out runs/stress-references.json
```

For a CPU-only comparison use `--solvers cpu,ngsolve-cg,calculix-cg,cpu1`. Use `--threads` and `--cpus` to control worker count and inherited CPU affinity. The recorded runs used eight workers and `--cpus 0,1,2,3,4,5,6,7`, one logical CPU per physical core on this host. The driver rotates execution order between repetitions. It saves per-run logs and the last displacement field for each solver and case under `runs/benchmark` and writes the raw samples to the requested JSON file. `--work` selects another scratch directory.

```sh
python3 benchmarks/summary.py runs/iterative.json
python3 benchmarks/summary.py runs/iterative.json --baseline benchmarks/results/iterative.json --max-slowdown 0.15
```

The optional performance gate compares median process wall times on matching hardware, meshes, loads, thread settings, and tolerances. Choose the slowdown threshold for the noise of the target machine. The correctness gates run on every timed solution independently of that threshold.
