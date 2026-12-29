#!/usr/bin/env bash
# Run from the repository root. Measurements and profiling use fresh processes.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "usage: $0 BASELINE_BINARY PULSE_REFERENCE OUT_DIR 'CPU and GPU'" >&2
    exit 2
fi
old=$1
pulse=$2
out=$3
machine=$4
bin=${CARGO_TARGET_DIR:-target}/release/fast-fea
if [[ ! -x $old || ! -f $pulse || -e $out || -z $machine || $old -ef $bin ]]; then
    echo "Supply a saved baseline executable, pulse reference, fresh directory and hardware description." >&2
    exit 2
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
PYTHONPATH=benchmarks/seismic python3 -c 'from refresh import source_digest; print(source_digest())' > "$out/source.sha256"
cargo build --release --locked --features cuda
if cmp -s "$bin" "$old"; then
    echo "Use a baseline from a different build." >&2
    exit 2
fi
# Cargo can replace the release executable when tests build other feature sets.
# Keep both binaries fixed across every timed launch and the final audit.
cp "$bin" "$out/current-binary"
cp "$old" "$out/baseline-binary"
bin="$out/current-binary"
old="$out/baseline-binary"
unset CUBLAS_WORKSPACE_CONFIG
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--binary "$bin" --baseline-binary "$old" --repeat 5)
single() {
    local label=$1
    shift
    taskset -c "${FRAME_CPUS:-0-7}" python3 benchmarks/seismic/scale.py "${common[@]}" \
        --newton modified --compare-elastic --out "$out/$label" "$@"
}
suite() {
    local label=$1
    shift
    python3 benchmarks/seismic/throughput.py "${common[@]}" --out "$out/suite-$label" \
        --cpu-solver elastic_condensed --cuda-solver sparse "$@"
}
wide=tests/reference/seismic/frame-48-8.json.gz
single recorded-frame --recorded --stories 12 --bays 6 \
    --reference tests/reference/seismic/frame-12-6-ridgecrest.json.gz
single single-wide --stories 48 --bays 8 --reference "$wide"
single single-long --stories 12 --bays 6 --pulses 3 --reference "$pulse"
single recorded --recorded
suite wide --workers 4 --stories 48 --bays 8 --motions 4 --reference "$wide"
suite long --workers 11 --pulses 3 --reference "$pulse"
taskset -c 0-3 python3 benchmarks/seismic/parallel.py --binary "$bin" --out "$out/parallel"
python3 benchmarks/seismic/refresh.py --collect "$out" --machine "$machine" --binary "$bin" \
    --label "${FRAME_LABEL:-}"
