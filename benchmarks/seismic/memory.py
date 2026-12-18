"""Sample total GPU memory for checked CUDA profiles in a scale.py experiment."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from measure import ROOT, require


def sample_process(command, label):
    samples = []
    start = time.monotonic()
    with subprocess.Popen(command, stdout=subprocess.DEVNULL) as process:
        while process.poll() is None:
            report = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            for line in report.splitlines():
                pid, used = line.split(",")
                if pid.strip() == str(process.pid):
                    samples.append((time.monotonic() - start, int(used)))
            time.sleep(0.02)
        require(process.returncode == 0 and samples, f"failed or missing GPU readings for {label}")
    return samples


def sample(binary, experiment, out, label):
    command = [
        binary,
        "--analysis",
        "structure",
        "--backend",
        "cuda",
        "--model",
        experiment / "model.json",
        "--suite",
        experiment / f"profile-{label}.json",
        "--out",
        out,
    ]
    samples = sample_process(command, label)
    record = json.loads((out / "case-0000.json").read_text())
    profile = experiment / f"profile-{label}" / "case-0000.json"
    expected = json.loads(profile.read_text())
    require(
        record["history"] == expected["history"]
        and record["linear_solver"] == expected["linear_solver"]
        and "full_retry" not in record["gpu"],
        f"result differs from the checked profile for {label}",
    )
    return {
        "solver": label,
        "explicit_bytes": record["gpu"]["allocated_bytes"],
        "max_observed_mib": max(value for _, value in samples),
        "samples_s_mib": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument("--baseline-binary", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = args.experiment / "results.json"
    data = json.loads(source.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    runs = []
    for row in data["profiles"]:
        label = row["solver"]
        if not row["gpu"]:
            continue
        baseline = label.startswith("baseline_")
        binary = args.baseline_binary if baseline else args.binary
        digest = data["baseline_sha256" if baseline else "binary_sha256"]
        require(
            binary and hashlib.sha256(binary.read_bytes()).hexdigest() == digest, "wrong binary"
        )
        runs.append(sample(binary, args.experiment, args.out / label, label))
    require(runs, "missing CUDA profiles")
    report = {"experiment_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "runs": runs}
    (args.out / "memory.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
