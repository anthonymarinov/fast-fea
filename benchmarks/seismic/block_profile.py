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


def submissions(db, gpu):
    """Count host submissions separately from kernels executed by a graph."""
    # Nsight exports driver API calls in the runtime table on some releases.
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    calls = {}
    for table in ("CUPTI_ACTIVITY_KIND_DRIVER", "CUPTI_ACTIVITY_KIND_RUNTIME"):
        if table not in tables:
            continue
        for name, count, elapsed in db.execute(f"""
            SELECT s.value, count(*), sum(a.end - a.start)
            FROM {table} AS a JOIN StringIds AS s ON a.nameId = s.id
            GROUP BY s.value
        """):
            for api in (
                "cuLaunchKernel",
                "cuGraphLaunch",
                "cuGraphAddKernelNode",
                "cuGraphInstantiateWithFlags",
                "cuStreamSynchronize",
                "cuMemcpyDtoHAsync",
                "cuMemcpyHtoDAsync",
            ):
                if name == api or name.startswith(api + "_"):
                    item = calls.setdefault(api, {"calls": 0, "time_ns": 0})
                    item["calls"] += count
                    item["time_ns"] += elapsed
    graphs = gpu.get("graph_launches", 0)
    require("cuLaunchKernel" in calls, "missing CUDA driver activity")
    require(calls.get("cuGraphLaunch", {}).get("calls", 0) == graphs, "graph launch mismatch")
    # Direct calls have distinct correlation IDs. All nodes of one graph
    # replay share the ID of the host launch, even across kernel names.
    direct, replays, nodes = db.execute("""
        SELECT count(DISTINCT CASE WHEN coalesce(k.graphId, 0) = 0 THEN k.correlationId END),
               count(DISTINCT CASE WHEN k.graphId > 0 THEN k.correlationId END),
               sum(CASE WHEN k.graphId > 0 THEN 1 ELSE 0 END)
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS s ON k.shortName = s.id
        WHERE s.value IN ('frame_rows', 'frame_coupling') AND k.gridY = 1
    """).fetchone()
    require(replays == graphs, "missing graph replay kernels")
    if gpu.get("graph_builds") == 1:
        require(nodes == graphs * gpu["block_stages"], "incomplete graph node trace")
    copies = {}
    for kind, count, size, elapsed in db.execute("""
        SELECT copyKind, count(*), sum(bytes), sum(end - start)
        FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind IN (1, 2) GROUP BY copyKind
    """):
        direction = "host_to_device" if kind == 1 else "device_to_host"
        copies[direction] = {"copies": count, "bytes": size, "time_ns": elapsed}
    for direction in ("host_to_device", "device_to_host"):
        require(
            copies.get(direction, {}).get("bytes", 0) >= gpu[direction + "_bytes"],
            f"incomplete {direction} transfers",
        )
    return {
        "correction_submissions": direct + replays,
        "graph_kernels": nodes,
        "driver_api": calls,
        "device_copies": copies,
    }


def profile(args, binary, row):
    label = row["solver"]
    stem = args.out / label
    case = args.experiment / f"profile-{label}"
    subprocess.run(
        [
            "nsys",
            "profile",
            "--trace=cuda",
            "--cuda-graph-trace=node",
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
        stats.update(submissions(db, result["gpu"]))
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
