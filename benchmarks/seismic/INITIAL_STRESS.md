# Reducing factorization work when many hinges yield

On the [three-station frame](ROWS.md#three-recorded-stations-with-widespread-yielding), the new CUDA kernel saved **8.8%** of process time with the same modified Newton method. Opting into `"newton": "initial_stress"` brought the total saving to **37.1%** relative to the previous CUDA build. The default remains full Newton. The README benchmarks continue to use modified Newton.

## Whole-suite time

The frame has 312 equations and up to 240 changing rows. Both ends of every beam yielded in each recording. We ran CI.CLC, CI.CCC and CI.TOW2 simultaneously with one worker per station. All three windows come from the same Ridgecrest event. The frame geometry, spring properties and loading are for numerical tests. They have no project calibration.

| Method and build | Median seconds (range) | Median with independent checks |
|---|---:|---:|
| Hybrid CUDA, modified, previous | 2.132 (2.075–2.174) | 3.695 |
| Hybrid CUDA, modified | 1.944 (1.903–1.990) | 3.530 |
| Hybrid CUDA, initial stress | **1.341 (1.302–1.358)** | **2.901** |
| Sparse CPU LU, modified | 1.712 (1.699–1.733) | 3.266 |
| Sparse CPU LU, initial stress | 1.494 (1.487–1.502) | 3.055 |

The [25 trials](results/initial-stress.json) rotate five configurations through each launch position once. These are process times through output and exit on 24 December 2026, Ryzen 7 3700X, GeForce RTX 5060 Ti, Linux, Rust 1.100.1 and driver 620.85.02. The jobs used CPUs 4–7 with one library thread per worker. Other work ran on CPUs 0–3. The CPU used sparse LU because most rows can change. CUDA shared a gravity solution and sparse anchor data. The CPU workers each solved gravity. The [earlier independent OpenSees control](ROWS.md#three-recorded-stations-with-widespread-yielding) used a different affinity.

The CUDA advantage over CPU with initial stress was 10.2% for the process and 5.0% including independent verification. Gains depend on the workload. On the localized 12-story CI.CLC frame with modified Newton, the paired CUDA median went from 1.866 to 1.886 s. For four simultaneous 48-story, eight-bay pulses it went from 1.681 to 1.672 s. Those small changes do not establish a general speedup.

## What changed

* The [CUDA projection](../../kernels/src/structure.rs) uses one thread per reduced matrix entry when every participating sparse row has eight or fewer coefficients. It preserves the prior warp reduction order, including zero padding. Wider rows use the existing warp path. Pivoting, solver status checks and the full linear residual check remain in place.
* The [optional iteration](../../src/structure/history.rs) starts from the equilibrated gravity axial force in each P–Δ column. It includes the symmetric transverse stiffness contribution in the fixed operator. It can reuse factors across steps while the step size and all spring tangents match. Every residual uses current geometric forces and current spring trials from the last accepted state. Damping still uses the original initial stiffness.
* When the residual fails to halve, or five corrections leave the step unconverged, the attempt switches to full Newton. It replaces the gravity stiffness with the complete current geometric derivative, including nonsymmetric coupling. Step limits, equilibrium tolerances, rollback and cutbacks are unchanged. A restart reconstructs the gravity operator before using the saved dynamic state. With profiling enabled, `initial_stress_fallbacks` counts switches to full Newton.

For the whole CUDA suite the optional method took **23,906 corrections** versus 19,570 with modified Newton. It reduced pivoted factorizations from **10,914 to 6,626** and the sum of their matrix orders from **1,017,431 to 233,046**. More corrections can cost time on other models.

| CI.CCC only, one worker | All projection kernels | Pivoted LU kernels | All GPU kernels |
|---|---:|---:|---:|
| Previous, modified | 171.5 ms | 606.4 ms | 1,013.0 ms |
| Current, modified | 67.1 ms | 609.1 ms | 912.1 ms |
| Current, initial stress | 33.8 ms | 157.5 ms | 351.4 ms |

These [Nsight Systems samples](results/initial-stress-trace.json) sum kernel durations from separate instrumented runs. Counts include gravity. Each trace reproduced the signed response digest of its corresponding unprofiled station. The [trace reader](factor_windows.py) checked all 3,968, 3,968 and 2,813 pivot launches against the preceding matrix projection on the same stream.

## Verification and failure cases

All 15 modified-Newton CUDA histories reproduced their previous-build numerical digests. All 25 launches passed the [signed OpenSees checks](measure.py), with no cutbacks or full GPU retries. The maximum normalized channel error was below 1.68 × 10⁻¹¹. Absolute tolerances applied to every sample. [Five-story refinement](results/initial-stress-refinement.json) compared each backend with OpenSees on matching 10, 5, 2.5 and 1.25 ms grids. All eight comparisons yielded 16 hinges. The maximum normalized error was below 4.8 × 10⁻¹¹.

The [recovery study](recovery.py) stretched the nonlinear S1 pulse to sample intervals of 20, 40, 80 and 120 ms, with signed scale factors [s, −0.8s] for s of 1, 3 and 6. All three Newton strategies hit the 20-correction limit on the same five of twelve inputs with bisection disabled. With a maximum depth of four, each completed all twelve with 21 bisections in total. On [CPU](results/initial-stress-recovery-cpu.json) and [CUDA](results/initial-stress-recovery-cuda.json) every accepted time matched full Newton on the same backend. Maximum differences in signed hinge rotations and moments were below 6 × 10⁻¹⁵ rad and 3.3 × 10⁻⁷ N·m. This checks recovery against full Newton. These deliberately distorted signals have no independent engineering interpretation.

## Reproduce

Use the [station reference procedure](ROWS.md#reproduce) to create `runs/stations/reference.json`. Set `OLD` to a CUDA release built from the prior solver at `976e42e`. Use the current release at `6db00e4` for the study. The [OpenSees environment](README.md#verification-and-timing) is needed when generating new references.

```sh
cargo build --release --locked --features cuda
taskset -c 4-7 python3 benchmarks/seismic/initial_stress.py \
  --reference runs/stations/reference.json --baseline-binary "$OLD" --out runs/stress
.venv-seismic/bin/python benchmarks/seismic/refine.py --cuda --cpu-solver elastic_condensed \
  --newton initial_stress --out runs/refine-stress
for backend in cpu cuda; do
  python3 benchmarks/seismic/recovery.py --backend "$backend" --out "runs/limits-$backend"
done
```

For each kernel trace, keep only the second case of the station suite, set `profile` to true and the specified `newton` strategy. Run the binary with one CUDA worker under `nsys profile --trace=cuda --sample=none --cpuctxsw=none`. Use `nsys stats --report cuda_gpu_kern_sum` and sum all `getrf_pivot` variants and both `frame_project` kernels separately.
