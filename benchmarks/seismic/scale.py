"""Generate a larger frame, check signed histories and time fresh processes."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from cases import motion, nonlinear
from measure import HERE, ROOT, check, require


def child_cpu_time():
    # scale.py runs only one subprocess at a time. Account for all host
    # threads, including the CUDA driver, between two completed children.
    if os.name != "posix":
        return None
    import resource

    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def read_reference(path):
    with gzip.open(path) if path.suffix == ".gz" else path.open("rb") as file:
        return json.load(file)


def single_reference(path, case):
    saved = read_reference(path)
    if "cases" not in saved:
        return saved
    matches = [c for c in saved["cases"] if c["id"] == case["id"]]
    require(matches == [case], "missing, duplicate or mismatched reference motion")
    return {
        "case": matches[0],
        "model": saved["model"],
        "opensees": saved["opensees"],
        "response": saved["responses"][case["id"]],
    }


def recorded():
    model = json.loads((HERE / "ridgecrest.json").read_text())
    suite = json.loads((HERE / "ridgecrest-suite.json").read_text())
    reference = read_reference(ROOT / "tests/reference/seismic/ridgecrest.json.gz")
    require(
        reference["model"] == model and reference["case"] == suite["cases"][0],
        "recorded reference input mismatch",
    )
    return model, suite, reference


def generate(stories, bays, pulses=1):
    model = nonlinear(stories, bays)
    center = str(bays // 2) * 2
    corner = str(bays) * 2
    floors = range(1, stories + 1)
    drifts = [[f"{f - 1}{center}", f"{f}{center}"] for f in floors]
    drifts.append([f"{stories - 1}{corner}", f"{stories}{corner}"])
    suite = motion(model, [f"{stories}{center}", f"{stories}{corner}"], drifts)
    data = suite["cases"][0]["input"]
    # Repeat the imposed acceleration without resetting the structure.
    samples = data["ground_xy_m_s2"]
    data["ground_xy_m_s2"] = [samples[0]] + samples[1:] * pulses
    data["story_cuts"] = {
        f"story-{f}": [f"{f - 1}{i}{j}-{f}{i}{j}" for i in range(bays + 1) for j in range(bays + 1)]
        for f in floors
    }
    return model, suite


def recorded_frame(stories, bays):
    """Use the original two channels and time grid with a generated frame."""
    require(stories is not None and bays is not None, "specify both --stories and --bays")
    _, source, _ = recorded()
    model, suite = generate(stories, bays)
    case = suite["cases"][0]
    motion = source["cases"][0]
    case["id"] = f"{motion['id']}-{stories}-{bays}"
    for key in ("ground_xy_m_s2", "scale_xy", "dt_s", "residual_window_s"):
        case["input"][key] = motion["input"][key]
    return model, suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stories", type=int)
    parser.add_argument("--bays", type=int)
    parser.add_argument(
        "--pulses", type=int, default=1, help="Pulse cycles in one continuous history"
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--newton", choices=["modified", "full"], default="modified")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument(
        "--reference", type=Path, help="Existing OpenSees output for this exact input"
    )
    config = parser.add_mutually_exclusive_group()
    config.add_argument("--dense", action="store_true")
    config.add_argument(
        "--compare-elastic",
        action="store_true",
        help="Compare elastic CPU and sparse CUDA on each build, including the baseline",
    )
    config.add_argument(
        "--compare-active",
        action="store_true",
        help="Compare CPU condensed and sparse CUDA on each supplied build",
    )
    parser.add_argument(
        "--recorded",
        action="store_true",
        help="Use Ridgecrest on the bundled irregular frame or specify both dimensions for a regular frame",
    )
    config.add_argument(
        "--compare-cuda",
        action="store_true",
        help="Rotate CPU and hybrid CUDA trials using one binary",
    )
    config.add_argument(
        "--compare-condensed",
        action="store_true",
        help="Compare only the matched CPU and GPU updates",
    )
    config.add_argument(
        "--compare-sparse-cuda",
        action="store_true",
        help="Compare CPU updates and sparse GPU blocks, plus dense GPU anchors where supported",
    )
    parser.add_argument(
        "--baseline-binary",
        type=Path,
        help="Prior build for --compare-active or --compare-elastic, or prior dense anchor for --compare-sparse-cuda",
    )
    parser.add_argument(
        "--elastic-cpu",
        action="store_true",
        help="Also time the current CPU elastic Cholesky anchor with --compare-active",
    )
    args = parser.parse_args()
    require(not args.elastic_cpu or args.compare_active, "--elastic-cpu requires --compare-active")
    require(min(args.repeat, args.pulses) >= 1, "repeat and pulses must be positive")
    reference = None
    if args.recorded:
        require(args.pulses == 1, "recorded motion cannot be repeated with --pulses")
    if args.recorded and args.stories is None and args.bays is None:
        require(not args.reference, "the irregular frame uses its bundled reference")
        args.stories, args.bays = 5, 2
        model, suite, reference = recorded()
    elif args.recorded:
        model, suite = recorded_frame(args.stories, args.bays)
    else:
        args.stories = 3 if args.stories is None else args.stories
        args.bays = 2 if args.bays is None else args.bays
        model, suite = generate(args.stories, args.bays, args.pulses)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    model_path = out / "model.json"
    model_path.write_text(json.dumps(model))
    case = suite["cases"][0]
    if args.reference:
        reference = single_reference(args.reference, case)
        require(
            reference["model"] == model and reference["case"] == case,
            "reference input mismatch",
        )
    elif reference is None:
        from reference import evaluate, ops

        reference = {
            "model": model,
            "case": case,
            "opensees": ops.version(),
            "response": evaluate(model, case),
        }
        (out / "reference.json").write_text(json.dumps(reference, allow_nan=False))
        ops.wipe()
    target = reference["response"]
    data = case["input"]
    methods = ["dense" if args.dense else "sparse"]
    # Three unconstrained coordinates per physical joint plus the three
    # master coordinates and four independent spring rotations per floor.
    n = args.stories * (3 * (args.bays + 1) ** 2 + 7)
    if args.compare_cuda:
        if n <= 512:
            methods.append("dense")
        methods.append("condensed")
        if n <= 4096:
            methods.extend(["cuda_dense", "cuda_condensed"])
        methods.append("cuda_sparse")
    if args.compare_condensed:
        methods = ["condensed", "cuda_condensed"]
    if args.compare_sparse_cuda:
        methods = ["condensed", "cuda_sparse"]
        if n <= 4096:
            methods.append("cuda_condensed")
    if args.compare_active or args.compare_elastic:
        cpu = "elastic_condensed" if args.compare_elastic else "condensed"
        methods = [cpu, "cuda_sparse"]
        if args.elastic_cpu:
            methods.append("elastic_condensed")
        if args.baseline_binary:
            methods += [f"baseline_{cpu}", "baseline_cuda_sparse"]
    elif args.baseline_binary:
        require(
            args.compare_sparse_cuda and n <= 4096,
            "baseline requires --compare-sparse-cuda and <=4096 equations",
        )
        methods.append("baseline_cuda_condensed")
    results = {
        "stories": args.stories,
        **({"cpu_control": "elastic_condensed"} if args.compare_elastic else {}),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        **({"motion": case["id"]} if args.recorded else {"pulses": args.pulses}),
        "bays": args.bays,
        "opensees": reference["opensees"],
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(json.dumps(target, sort_keys=True).encode()).hexdigest(),
        "newton": args.newton,
        "runs": [],
        "profiles": [],
    }
    if args.baseline_binary:
        results["baseline_sha256"] = hashlib.sha256(args.baseline_binary.read_bytes()).hexdigest()
    for k in range(args.repeat + 1):
        for label in methods:
            method = label.removeprefix("baseline_")
            binary = args.baseline_binary if method != label else args.binary
            backend = "cuda" if method.startswith("cuda_") else "cpu"
            profile = k == args.repeat
            data.update(
                newton=args.newton,
                linear_solver=method.removeprefix("cuda_"),
                equilibrium_rtol=1e-12,
                profile=profile,
            )
            folder = out / (f"profile-{label}" if profile else f"run-{k}-{label}")
            path = folder.with_suffix(".json")
            path.write_text(json.dumps(suite))
            cpu_start = child_cpu_time()
            start = time.perf_counter()
            subprocess.run(
                [
                    binary,
                    "--analysis",
                    "structure",
                    "--backend",
                    backend,
                    "--model",
                    model_path,
                    "--suite",
                    path,
                    "--out",
                    folder,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            wall = time.perf_counter() - start
            cpu_end = child_cpu_time()
            m = json.loads((folder / "manifest.json").read_text())
            require(
                m["failed"] == 0
                and len(m["cases"]) == 1
                and m["cases"][0]["id"] == case["id"]
                and m["cases"][0]["status"] == "ok"
                and m["backend"] == backend,
                "backend or status mismatch",
            )
            payload = (folder / m["cases"][0]["file"]).read_bytes()
            result = json.loads(payload)
            require(
                result["linear_solver"] == method and result["newton"] == args.newton,
                "solver mismatch",
            )
            if backend == "cuda":
                require(
                    result["gpu"]["solves"] > 0 and result["gpu"]["factorizations"] > 0,
                    "no device work",
                )
                gpu = result["gpu"]
                require("full_retry" not in gpu, "CUDA required a full factorization retry")
                if method == "cuda_sparse":
                    require(
                        gpu["sparse_anchors"] > 0
                        and gpu["block_entries"] > 0
                        and gpu["factorizations"] == gpu["reduced_factorizations"],
                        "missing sparse CUDA anchor or unexpected full LU",
                    )
                if method in ("cuda_condensed", "cuda_sparse"):
                    require(gpu["reduced_factorizations"] > 0, "no condensed CUDA work")
                if (args.compare_active or args.compare_elastic) and method == label:
                    require(
                        0 < gpu["reduced_rows_min"] <= gpu["reduced_rows_max"] <= gpu["update_rows"]
                        and gpu["reduced_rows_min"] * gpu["reduced_factorizations"]
                        <= gpu["reduced_rows_total"]
                        <= gpu["reduced_rows_max"] * gpu["reduced_factorizations"],
                        "inconsistent reduced dimensions",
                    )
            error = check(result, target, len(data["ground_xy_m_s2"]), data["dt_s"])
            row = {
                "solver": label,
                "solver_wall_s": wall,
                "checked_wall_s": time.perf_counter() - start,
                "suite_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "case_file_sha256": hashlib.sha256(payload).hexdigest(),
                "factors": result["dynamic_factorizations"],
                "error": error,
            }
            if cpu_start is not None:
                row["host_cpu_s"] = cpu_end - cpu_start
            if profile:
                row.update(phases=result["profile"], gpu=result["gpu"])
                results.update(
                    equations=m["equations"],
                    entries=m["entries"],
                    members=m["members"],
                    springs=len(model["springs"]),
                )
                results["profiles"].append(row)
            else:
                results["runs"].append(row)
        methods.append(methods.pop(0))
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(out / "results.json")


if __name__ == "__main__":
    main()
