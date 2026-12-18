"""Replay checked sparse GPU histories under Nsight and separate vector and matrix work."""

import argparse
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path

from measure import ROOT, require


def summarize(db):
    """Older kernels used a grid row per RHS. Tiled kernels identify batches by name."""
    data = db.execute(
        """
        SELECT s.value, k.gridY, count(*), sum(k.end - k.start)
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        JOIN StringIds AS s ON k.shortName = s.id
        GROUP BY s.value, k.gridY ORDER BY s.value, k.gridY
        """
    )
    rows = []
    other = {}
    total = 0
    for name, grid_y, count, time_ns in data:
        require(time_ns > 0 and grid_y > 0, f"invalid kernel activity for {name}")
        total += time_ns
        if name in ("frame_rows", "frame_rows_many", "frame_coupling", "frame_coupling_many"):
            batch = name.endswith("_many") or grid_y > 1
            rows.append(
                {
                    "kernel": name,
                    "grid_y": grid_y,
                    "kind": "influence" if batch else "correction",
                    "launches": count,
                    "time_ns": time_ns,
                }
            )
        else:
            item = other.setdefault(name, {"launches": 0, "time_ns": 0})
            item["launches"] += count
            item["time_ns"] += time_ns
    report = {"total_kernel_ns": total, "blocks": rows, "other_kernels": other}
    for kind in ("influence", "correction"):
        matches = [row for row in rows if row["kind"] == kind]
        require(matches, f"missing {kind} kernels")
        report[kind] = {key: sum(row[key] for row in matches) for key in ("launches", "time_ns")}
    return report


def profile(args, binary, row):
    label = row["solver"]
    stem = args.out / label
    case = args.experiment / f"profile-{label}"
    subprocess.run(
        [
            "nsys",
            "profile",
            "--trace=cuda",
            "--sample=none",
            "--cpuctxsw=none",
            "--export=sqlite",
            "-o",
            stem,
            binary,
            "--analysis",
            "structure",
            "--backend",
            "cuda",
            "--model",
            args.experiment / "model.json",
            "--suite",
            case.with_suffix(".json"),
            "--out",
            stem,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    manifest = json.loads((stem / "manifest.json").read_text())
    (status,) = manifest["cases"]
    require(
        manifest["backend"] == "cuda" and not manifest["failed"] and status["status"] == "ok",
        "failed profile",
    )
    result = json.loads((stem / status["file"]).read_text())
    expected = json.loads((case / "case-0000.json").read_text())
    require(expected["gpu"] == row["gpu"], f"wrong source profile for {label}")
    require(
        result["linear_solver"] == "cuda_sparse"
        and "full_retry" not in result["gpu"]
        and result["gpu"]["update_rows"] > 1
        and result["gpu"]["influence_solves"] > 0,
        "expected multiple influence columns and no full retry",
    )
    for key in ("history", "accepted", "cutbacks", "gpu"):
        require(result[key] == expected[key], f"{key} differs from the checked run for {label}")
    with sqlite3.connect(
        stem.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        stats = summarize(db)
    for kind, counter in (("correction", "solves"), ("influence", "influence_solves")):
        calls = result["gpu"][counter]
        require(calls > 0 and stats[kind]["launches"] >= 2 * calls, f"incomplete {kind} trace")
        stats[kind]["applications"] = calls
    return {"solver": label, **stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, required=True, help="scale.py --compare-active output"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument("--baseline-binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.experiment / "results.json"
    experiment = json.loads(source.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    require(
        hashlib.sha256((args.experiment / "model.json").read_bytes()).hexdigest()
        == experiment["model_sha256"],
        "wrong model",
    )
    profiles = []
    for row in experiment["profiles"]:
        label = row["solver"]
        if label not in ("cuda_sparse", "baseline_cuda_sparse"):
            continue
        baseline = label.startswith("baseline_")
        binary = args.baseline_binary if baseline else args.binary
        digest = experiment["baseline_sha256" if baseline else "binary_sha256"]
        require(
            binary and hashlib.sha256(binary.read_bytes()).hexdigest() == digest, "wrong binary"
        )
        profiles.append(profile(args, binary, row))
    require(profiles, "no sparse CUDA trials")
    report = {
        "experiment_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "nsight": subprocess.check_output(["nsys", "--version"], text=True).strip(),
        "profiles": profiles,
    }
    path = args.out / "blocks.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
