"""Exercise iteration limits and compare cutback grids against full Newton on S1."""

import argparse
import copy
import subprocess
from pathlib import Path

from measure import HERE, ROOT, require
from opensees_compare import read, save
from suite_profile import digest


def suite(method, depth):
    original = read(HERE / "s1-nonlinear-suite.json")["cases"][0]
    cases = []
    for dt in (0.02, 0.04, 0.08, 0.12):
        for scale in (1, 3, 6):
            case = copy.deepcopy(original)
            case["id"] = f"{dt:g}-{scale}"
            case["input"].update(
                newton=method,
                dt_s=dt,
                linear_solver="sparse",
                profile=True,
                scale_xy=[scale, -0.8 * scale],
                equilibrium_rtol=1e-12,
                max_cutbacks=depth,
            )
            cases.append(case)
    return {"version": 1, "cases": cases}


def compare(actual, target):
    def grid(record):
        return [(s["time_s"], s["dt_s"]) for s in record["accepted"]]

    require(grid(actual) == grid(target), "different accepted steps")
    a, b = actual["history"], target["history"]
    require(a["time_s"] == b["time_s"] and len(a["time_s"]) == 91, "wrong reporting grid")
    require(
        a["springs"].keys() == b["springs"].keys() and len(a["springs"]) == 12, "missing hinges"
    )
    errors = {}
    for key, tolerance in (("rotation_rad", 1e-10), ("moment_nm", 1e-4)):
        largest = 0.0
        for name, values in a["springs"].items():
            require(len(values[key]) == 91, "missing samples")
            for x, y in zip(values[key], b["springs"][name][key], strict=True):
                require(abs(x - y) <= tolerance, f"{key} differs from full Newton")
                largest = max(largest, abs(x - y))
        errors[key] = largest
    return errors


def run(args, method, depth):
    deck = suite(method, depth)
    out = args.out / f"{method}-{depth}"
    path = out.with_suffix(".json")
    save(path, deck)
    job = subprocess.run(
        [
            args.binary,
            "--analysis",
            "structure",
            "--backend",
            args.backend,
            "--threads",
            "1",
            "--model",
            HERE / "s1-nonlinear.json",
            "--suite",
            path,
            "--out",
            out,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    manifest = read(out / "manifest.json")
    require(
        manifest["backend"] == args.backend and manifest["workers"] == 1, "wrong backend or workers"
    )
    records = {}
    failed = []
    for case, status in zip(deck["cases"], manifest["cases"], strict=True):
        key = case["id"]
        require(key == status["id"], "wrong motion")
        if status["status"] == "failed":
            require(depth == 0 and "Newton limit 20" in status["error"], status["error"])
            failed.append(key)
            continue
        require(status["status"] == "ok", "unexpected motion status")
        data = read(out / status["file"])
        require(
            data["newton"] == method
            and data["linear_solver"] == ("cuda_sparse" if args.backend == "cuda" else "sparse")
            and "full_retry" not in (data["gpu"] or {}),
            "wrong method or retry",
        )
        records[key] = data
    require(
        len(failed) == manifest["failed"] and (job.returncode != 0) == bool(failed),
        "wrong exit status",
    )
    return records, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"binary_sha256": digest(args.binary), "backend": args.backend, "methods": {}}
    for method in ("full", "modified", "initial_stress"):
        _, failed = run(args, method, 0)
        records, _ = run(args, method, 4)
        if method == "full":
            reference = records
            failures = failed
        require(failed == failures and failed, "unexpected failure set")
        errors = [compare(record, reference[key]) for key, record in records.items()]
        report["methods"][method] = {
            "limits_without_cutbacks": failed,
            "finished_with_cutbacks": len(records),
            "bisections": sum(len(r["cutbacks"]) for r in records.values()),
            "max_abs_difference": {k: max(e[k] for e in errors) for k in errors[0]},
        }
    save(args.out / "results.json", report)


if __name__ == "__main__":
    main()
