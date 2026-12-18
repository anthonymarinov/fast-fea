# Hybrid CUDA frame experiment

**The CPU was faster on all four short records.** Every run passed the OpenSees checks. The GPU experiment establishes a working path for pivoted linear solves during nonlinear response histories. The frame state, element evaluation, Newton controller and verification remain on the CPU.

## Try it

Use the [CUDA build prerequisites](../../README.md#run-a-solve) and install the CUDA runtime libraries including [NVIDIA cuSOLVER](https://docs.nvidia.com/cuda/cusolver/index.html). From the repository root, use a fresh output directory.

```sh
cargo build --release --locked --features cuda
target/release/fast-fea --analysis structure --backend cuda \
  --model benchmarks/seismic/s1-nonlinear.json \
  --suite benchmarks/seismic/s1-nonlinear-suite.json --out runs/s1-cuda
```

The manifest must identify `cuda` and `hybrid-cusolver-lu`. A case that performed device work reports `linear_solver` as `cuda_dense` and includes a `gpu` object with the device name, explicit buffer allocation, transfer bytes, factorization and solve calls and status reads. Counters cover the current process including gravity. A completed checkpoint can be restored without new GPU work. Inspect counters before claiming GPU execution.

- The [CUDA wrapper](../../src/structure/cuda.rs) sends a fixed array of column-major offsets once per workspace. Each factorization uploads the stored sparse values. A [Rust PTX kernel](../../kernels/src/lib.rs) scatters them into a zeroed dense device matrix.
- cuSOLVER computes a double-precision LU with partial pivoting and solves each correction on the same stream. The factor and workspace remain on the device between compatible solves. The host checks library status, pivot failures, the linear residual and the updated nonlinear equilibrium. Device errors never select a CPU fallback.
- Only history cases are supported. Omit `linear_solver` or specify `dense`. CPU sparse LU remains the default for CPU jobs. The CUDA experiment limits the dense buffer to 4,096 equations. Each worker checks available memory for its explicit buffers and owns a stream and solver handle. CUDA defaults to one worker. Concurrent workers can still compete for memory.
- The device allocation count excludes driver and library overhead. Status reads count explicit host checks. Transfer counters cover the application arrays and status values. They exclude internal library traffic. No complete device-resident nonlinear path has been measured.

## End-to-end results

Measured on 17 December 2026 using the solver at `7d40053` with an AMD Ryzen 7 3700X, an RTX 5060 Ti, driver 620.85.02, Linux x86-64 and OpenSees 3.8.0. Each cell is the median checked wall time in milliseconds over three fresh processes. The file links contain the samples, hashes and separate profiling runs. The CPU dense path is capped at 512 equations.

| Stories | Bays in each direction | Equations | Sparse CPU | Dense CPU | Hybrid CUDA |
|---:|---:|---:|---:|---:|---:|
| [3](results/scale-3-2.json) | 2 | 102 | 61.54 | 25.63 | 459.74 |
| [8](results/scale-8-2.json) | 2 | 272 | 233.39 | 137.42 | 623.22 |
| [6](results/scale-6-4.json) | 4 | 492 | 237.01 | 441.76 | 740.85 |
| [12](results/scale-12-4.json) | 4 | 984 | 508.48 | — | 1,526.61 |

Each configuration ran the same 90-step paired synthetic pulse with modified Newton. The runner rotates method order and uses the same CUDA-enabled binary for all methods. Time includes process launch, setup, gravity, input and output, device initialization, transfers and Python verification. Preparing the independent OpenSees reference is outside the timer. Device and filesystem caches were uncontrolled. The geometry and sparsity change with the story and bay counts. These measurements do not predict throughput for a real earthquake suite.

The slowest phase varied by model. For the 102-equation GPU profile, setup through gravity took 283 ms, including device initialization. At 984 equations, the dynamic factorization phase alone took 791 ms on GPU and 345 ms with sparse CPU LU. Only 20,132 entries of that 968,256-entry dense matrix belong to the original graph. The GPU profile recorded 30,017,808 bytes sent to the device, 2,237,472 bytes returned and 456 status reads. Keeping the sparsity pattern and amortizing initialization across many records are the next experiments. A crossover was not observed.

### Accuracy and reproducibility

The original 12-story modified-Newton run missed one absolute shear comparison by about 0.000006 N. Tightening the OpenSees reference convergence test did not explain it. Full Newton passed. The scaling runs use `equilibrium_rtol = 1e-12` for all methods, retaining the original [verification limits](MEASUREMENTS.md#numerical-evidence-and-limits). The largest measured normalized channel error was below 4 × 10⁻¹³. The prior [S1 CPU measurements](MEASUREMENTS.md) used the default criterion and a different binary. Compare methods within each experiment.

With the [OpenSees environment](README.md#verification-and-timing) available, run the following from the repository root.

```sh
cargo build --release --locked --features cuda
for size in 3-2 8-2 6-4 12-4; do
  .venv-seismic/bin/python benchmarks/seismic/scale.py \
    --stories "${size%-*}" --bays "${size#*-}" --repeat 3 --compare-cuda \
    --out "runs/scale-$size"
done
```

[The runner](scale.py) saves each generated model, reference, input suite, output and timing summary. Pass `--reference runs/scale-12-4/reference.json` with the same dimensions and a new output directory to reuse an independent result. The runner checks the model and case before reuse. Omit `--compare-cuda` for sparse CPU only. Use `--dense` to run the bounded CPU dense solver alone.
