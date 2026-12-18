"""Compare CPU and CUDA row updates for eleven signed two-component pulses."""

import argparse
import copy
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from measure import ROOT, check, require
from scale import generate


def motions(case):
    """One canonical pulse, then ten paired synthetic frequency variants."""
    cases = [case]
    for k in range(1, 11):
        variant = copy.deepcopy(case)
        variant["id"] = f"pair-{k:02d}"
        data = variant["input"]
        for i, pair in enumerate(data["ground_xy_m_s2"]):
            t = i * data["dt_s"]
            if t < 1.2:
                for d, frequency in enumerate([1.1 + 0.14 * k, 2.75 - 0.12 * k]):
                    a = 3 * math.sin(math.pi * t / 1.2) ** 2
                    pair[d] = round(a * math.sin(math.tau * frequency * t), 10)
        cases.append(variant)
    return cases


def references(args, model, cases):
    if args.reference:
        saved = json.loads(args.reference.read_text())
        require(saved["model"] == model and saved["cases"] == cases, "reference input mismatch")
    else:
        from reference import evaluate, ops

        responses = {}
        for case in cases:
            responses[case["id"]] = evaluate(model, case)
            ops.wipe()
        saved = {"model": model, "cases": cases, "responses": responses, "opensees": ops.version()}
        (args.out / "reference.json").write_text(json.dumps(saved, allow_nan=False))
    return saved


def run(args, folder, backend, workers, cases, targets):
    start = time.perf_counter()
    subprocess.run(
        [
            args.binary,
            "--analysis",
            "structure",
            "--backend",
            backend,
            "--threads",
            str(workers),
            "--model",
            args.out / "model.json",
            "--suite",
            args.out / "suite.json",
            "--out",
            folder,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    elapsed = time.perf_counter() - start
    manifest = json.loads((folder / "manifest.json").read_text())
    require(
        manifest["failed"] == 0
        and manifest["backend"] == backend
        and manifest["workers"] == workers,
        "backend, workers or status mismatch",
    )
    errors = []
    reuse = 0
    factors = 0
    for status, case in zip(manifest["cases"], cases, strict=True):
        require(status["id"] == case["id"] and status["status"] == "ok", "missing or failed motion")
        result = json.loads((folder / status["file"]).read_text())
        solver = "cuda_condensed" if backend == "cuda" else "condensed"
        require(
            result["linear_solver"] == solver and result["newton"] == "modified", "wrong method"
        )
        if backend == "cuda":
            gpu = result["gpu"]
            require("full_retry" not in gpu and gpu["reduced_solves"] > 0, "missing CUDA update")
            reuse += int(gpu["workspace_reused"])
        data = case["input"]
        error = check(result, targets[case["id"]], len(data["ground_xy_m_s2"]), data["dt_s"])
        errors.append(dict(error, case=case["id"]))
        factors += result["dynamic_factorizations"]
    if backend == "cuda":
        require(reuse >= len(cases) - workers, "unexpected workspace reallocation")
    return {
        "backend": backend,
        "workers": workers,
        "solver_wall_s": elapsed,
        "checked_wall_s": time.perf_counter() - start,
        "slowest_case_s": max(s["elapsed_s"] for s in manifest["cases"]),
        "workspace_reuses": reuse,
        "dynamic_refreshes": factors,
        "worst": max(errors, key=lambda e: e["normalized_error"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument("--stories", type=int, default=12)
    parser.add_argument("--bays", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    args = parser.parse_args()
    require(args.repeat > 0 and all(1 <= w <= 11 for w in args.workers), "invalid trial counts")
    require(len(set(args.workers)) == len(args.workers), "duplicate worker counts")
    args.out.mkdir(parents=True, exist_ok=False)
    model, suite = generate(args.stories, args.bays)
    cases = motions(suite["cases"][0])
    ref = references(args, model, cases)
    for case in cases:
        case["input"].update(newton="modified", equilibrium_rtol=1e-12, linear_solver="condensed")
    suite["cases"] = cases
    model_path = args.out / "model.json"
    suite_path = args.out / "suite.json"
    model_path.write_text(json.dumps(model))
    suite_path.write_text(json.dumps(suite))
    report = {
        "stories": args.stories,
        "bays": args.bays,
        "motions": len(cases),
        "opensees": ref["opensees"],
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "suite_sha256": hashlib.sha256(suite_path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(
            json.dumps(ref["responses"], sort_keys=True).encode()
        ).hexdigest(),
        "runs": [],
    }
    trials = [(backend, w) for w in args.workers for backend in ("cpu", "cuda")]
    for i in range(args.repeat):
        for backend, workers in trials:
            folder = args.out / f"run-{i}-{backend}-{workers}"
            report["runs"].append(run(args, folder, backend, workers, cases, ref["responses"]))
        trials.append(trials.pop(0))
    path = args.out / "results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
