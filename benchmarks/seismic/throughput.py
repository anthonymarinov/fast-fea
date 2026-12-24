"""Compare CPU and CUDA histories for synthetic pulses or a recorded station suite."""

import argparse
import copy
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from measure import ROOT, check, require
from scale import generate, read_reference


def motions(case, pulses=1):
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
    # Repeat each frequency variant continuously. Never reset gravity,
    # displacements or hinge state at the cycle boundaries.
    for item in cases:
        data = item["input"]
        samples = data["ground_xy_m_s2"]
        data["ground_xy_m_s2"] = [samples[0]] + samples[1:] * pulses
    return cases


def references(args, model, cases):
    if args.reference:
        saved = read_reference(args.reference)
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


def sharing(results, solver):
    """Check only the uniform-gravity, fixed-step suites generated here."""
    count = len(results)
    shared = "gravity_reused" in results[0]
    require(all(("gravity_reused" in r) == shared for r in results), "mixed result formats")
    reuse = sum(int(r.get("gravity_reused", False)) for r in results)
    expected = (
        count - 1 if shared and solver in ("condensed", "elastic_condensed", "cuda_sparse") else 0
    )
    require(reuse == expected, "unexpected gravity reuse")
    summary = {"gravity_reuses": reuse}
    if solver != "cuda_sparse":
        return summary

    devices = [r["gpu"] for r in results]
    for record, gpu in zip(results, devices, strict=True):
        anchors = 2 - int(record.get("gravity_reused", False))
        require(
            gpu["sparse_anchors"] == anchors and gpu["block_entries"] > 0, "missing sparse anchor"
        )
        require(
            gpu["influence_solves"] + gpu.get("influence_cache_hits", 0) == anchors,
            "missing influence columns",
        )
    keys = [
        "sparse_anchors",
        "solves",
        "factorizations",
        "influence_solves",
        "host_to_device_bytes",
    ]
    if shared:
        keys += ["influence_cache_hits", "cache_bytes_added", "block_upload_bytes"]
    totals = {k: sum(g[k] for g in devices) for k in keys}
    require(
        sum(g["plan_cache_hits"] for g in devices) == totals["sparse_anchors"] - 2,
        "expected one gravity and one dynamic plan per suite",
    )
    if shared:
        require(
            totals["influence_solves"] == 2 and totals["influence_cache_hits"] == count - 1,
            "expected only two influence solves",
        )
        require(totals["block_upload_bytes"] > 0, "missing device upload")
        require((totals["cache_bytes_added"] > 0) == (count > 1), "incorrect cache size")
    return dict(summary, gpu_totals=totals)


def run(args, binary, folder, backend, workers, cases, targets, *, newton="modified"):
    start = time.perf_counter()
    subprocess.run(
        [
            binary,
            "--analysis",
            "structure",
            "--backend",
            backend,
            "--threads",
            str(workers),
            "--model",
            args.out / "model.json",
            "--suite",
            args.out / f"{backend}-suite.json",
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
    records = []
    hits = 0
    factors = 0
    stations = {}
    file_hashes = []
    for status, case in zip(manifest["cases"], cases, strict=True):
        require(status["id"] == case["id"] and status["status"] == "ok", "missing or failed motion")
        # Hash the same bytes that pass the numerical gate. A later read
        # can then distinguish changed output from a different solution.
        payload = (folder / status["file"]).read_bytes()
        file_hashes.append(hashlib.sha256(payload).hexdigest())
        result = json.loads(payload)
        solver = f"cuda_{args.cuda_solver}" if backend == "cuda" else args.cpu_solver
        require(result["linear_solver"] == solver and result["newton"] == newton, "wrong method")
        records.append({k: result[k] for k in ("gpu", "gravity_reused") if k in result})
        if backend == "cuda":
            gpu = result["gpu"]
            require("full_retry" not in gpu and gpu["reduced_solves"] > 0, "missing CUDA update")
            reuse += int(gpu["workspace_reused"])
            if args.cuda_solver == "sparse":
                hits += gpu["plan_cache_hits"]
        data = case["input"]
        try:
            error = check(result, targets[case["id"]], len(data["ground_xy_m_s2"]), data["dt_s"])
        except ValueError as exc:
            raise ValueError(
                f"{solver} motion {case['id']} failed verification with {exc}"
            ) from exc
        errors.append(dict(error, case=case["id"]))
        if args.stations:
            springs = result["history"]["springs"]
            yielded = sum(s["dissipated_j"][-1] > 0 for s in springs.values())
            require(yielded == len(springs) == 96, "expected yielding at every beam end")
            details = {
                "yielded": yielded,
                "cutbacks": len(result["cutbacks"]),
                "corrections": sum(a["corrections"] for a in result["accepted"]),
                "dynamic_refreshes": result["dynamic_factorizations"],
            }
            if backend == "cuda":
                details.update(
                    {
                        key: gpu[key]
                        for key in (
                            "update_rows",
                            "reduced_rows_total",
                            "reduced_rows_min",
                            "reduced_rows_max",
                            "reduced_factorizations",
                        )
                    }
                )
            stations[case["id"]] = details
        factors += result["dynamic_factorizations"]
    if backend == "cuda":
        require(reuse >= len(cases) - workers, "unexpected workspace reallocation")
    summary = sharing(records, solver)
    return {
        **summary,
        "backend": backend,
        "solver": solver,
        "plan_cache_hits": hits,
        "workers": workers,
        "solver_wall_s": elapsed,
        "checked_wall_s": time.perf_counter() - start,
        "slowest_case_s": max(s["elapsed_s"] for s in manifest["cases"]),
        "workspace_reuses": reuse,
        "dynamic_refreshes": factors,
        **({"stations": stations} if args.stations else {}),
        "case_file_sha256": file_hashes,
        "worst": max(errors, key=lambda e: e["normalized_error"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument(
        "--baseline-binary", type=Path, help="Rotate a second build into each trial"
    )
    parser.add_argument(
        "--stations",
        action="store_true",
        help="Three Ridgecrest stations on a four-story frame with 96 yielding hinges",
    )
    parser.add_argument("--stories", type=int)
    parser.add_argument("--bays", type=int)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--motions", type=int, choices=range(1, 12), help="First N motion pairs")
    parser.add_argument("--pulses", type=int, default=1, help="Continuous cycles per motion")
    parser.add_argument("--workers", nargs="+", type=int)
    parser.add_argument(
        "--cuda-only", action="store_true", help="Time GPU builds without CPU trials"
    )
    parser.add_argument("--cpu-solver", choices=("sparse", "condensed", "elastic_condensed"))
    parser.add_argument("--cuda-solver", choices=("condensed", "sparse"))
    args = parser.parse_args()
    if args.stations:
        require(
            args.stories is None
            and args.bays is None
            and args.motions is None
            and args.pulses == 1,
            "station suite uses a fixed model and all three recorded motions",
        )
        require(
            args.cpu_solver in (None, "sparse") and args.cuda_solver in (None, "sparse"),
            "use sparse CPU and CUDA solvers for widespread yielding",
        )
        args.stories, args.bays, args.motions = 4, 2, 3
        args.cpu_solver = args.cuda_solver = "sparse"
        if args.workers is None:
            args.workers = [3]
    else:
        args.stories = 12 if args.stories is None else args.stories
        args.bays = 6 if args.bays is None else args.bays
        args.motions = 11 if args.motions is None else args.motions
        args.cpu_solver = args.cpu_solver or "condensed"
        args.cuda_solver = args.cuda_solver or "condensed"
    if args.workers is None:
        args.workers = [w for w in (1, 2, 4, 8) if w <= args.motions]
    require(args.pulses > 0, "pulses must be positive")
    require(
        args.repeat > 0 and all(1 <= w <= args.motions for w in args.workers),
        "invalid trial counts",
    )
    require(len(set(args.workers)) == len(args.workers), "duplicate worker counts")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.stations:
        import stations

        model, suite = stations.generate()
        cases = suite["cases"]
    else:
        model, suite = generate(args.stories, args.bays)
        cases = motions(suite["cases"][0], args.pulses)[: args.motions]
    ref = references(args, model, cases)
    for case in cases:
        case["input"].update(
            newton="modified", equilibrium_rtol=1e-12, linear_solver=args.cpu_solver
        )
    suite["cases"] = cases
    model_path = args.out / "model.json"
    suite_path = args.out / "cpu-suite.json"
    cuda_path = args.out / "cuda-suite.json"
    model_path.write_text(json.dumps(model))
    suite_path.write_text(json.dumps(suite))
    cuda_suite = copy.deepcopy(suite)
    for case in cuda_suite["cases"]:
        case["input"]["linear_solver"] = args.cuda_solver
    cuda_path.write_text(json.dumps(cuda_suite))
    report = {
        "stories": args.stories,
        "bays": args.bays,
        "motions": len(cases),
        **({"stations": [c["id"] for c in cases]} if args.stations else {"pulses": args.pulses}),
        "opensees": ref["opensees"],
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "cuda_suite_sha256": hashlib.sha256(cuda_path.read_bytes()).hexdigest(),
        "suite_sha256": hashlib.sha256(suite_path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(
            json.dumps(ref["responses"], sort_keys=True).encode()
        ).hexdigest(),
        "runs": [],
    }
    builds = {"current": args.binary}
    if args.baseline_binary:
        builds["baseline"] = args.baseline_binary
        report["baseline_sha256"] = hashlib.sha256(args.baseline_binary.read_bytes()).hexdigest()
    backends = ("cuda",) if args.cuda_only else ("cpu", "cuda")
    trials = [(build, backend, w) for w in args.workers for build in builds for backend in backends]
    for i in range(args.repeat):
        for build, backend, workers in trials:
            prefix = "baseline-" if build == "baseline" else ""
            folder = args.out / f"{prefix}run-{i}-{backend}-{workers}"
            result = run(args, builds[build], folder, backend, workers, cases, ref["responses"])
            report["runs"].append(dict(result, build=build))
        trials.append(trials.pop(0))
    path = args.out / "results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
