"""Time fresh OpenSeesPy processes against checked scale.py --compare-active or --compare-elastic trials."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from measure import HERE, check, require
from suite_profile import digest, response_hash

ALGORITHMS = ("Newton", "ModifiedNewton")


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def launch(
    model,
    suite,
    algorithm,
    folder,
    max_iterations,
    *,
    threads=None,
    system="UmfPack",
    numberer="RCM",
):
    command = [
        sys.executable,
        HERE / "opensees_run.py",
        "--model",
        model,
        "--suite",
        suite,
        "--out",
        folder,
        "--algorithm",
        algorithm,
        "--max-iterations",
        str(max_iterations),
    ]
    command.extend(["--system", system, "--numberer", numberer])
    env = os.environ.copy()
    if threads is not None:
        require(threads > 0, "threads must be positive")
        command.extend(["--threads", str(threads)])
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[key] = str(threads)
    start = time.perf_counter()
    subprocess.run(command, check=True, env=env)
    return time.perf_counter() - start


def record_trial(model, suite, algorithm, folder, elapsed):
    file = folder / "case-0000.json"
    record = read(file)
    save(
        folder / "timing.json",
        {
            "algorithm": algorithm,
            "wall_s": elapsed,
            "model_sha256": digest(model),
            "suite_sha256": digest(suite),
            "case_sha256": digest(file),
            "timing": record["timing"],
            "opensees": record["opensees"],
            "python": sys.version.split()[0],
            "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
        },
    )


def run(model, suite, algorithm, folder, max_iterations, **settings):
    elapsed = launch(model, suite, algorithm, folder, max_iterations, **settings)
    record_trial(model, suite, algorithm, folder, elapsed)


def reference(folder, model, suite, case):
    trial = read(folder / "timing.json")
    path = folder / "case-0000.json"
    require(
        trial["model_sha256"] == digest(model) and trial["suite_sha256"] == digest(suite),
        "OpenSees input mismatch",
    )
    require(trial["case_sha256"] == digest(path), "changed OpenSees output")
    record = read(path)
    require(
        record["id"] == case["id"]
        and record["system"] in ("UmfPack", "SuperLU")
        and record["algorithm"] == trial["algorithm"] in ALGORITHMS
        and record["opensees"] == trial["opensees"]
        and record["timing"] == trial["timing"],
        "wrong OpenSees case or method",
    )
    trial["max_iterations"] = record.get("max_iterations", 30)
    t = trial["timing"]
    wall = trial["wall_s"]
    require(
        math.isfinite(wall)
        and t["steps"] == len(case["input"]["ground_xy_m_s2"]) - 1
        and t["steps"] * trial["max_iterations"] >= t["dynamic_iterations"] >= t["steps"] > 0
        and t["dynamic_analyze_s"] > 0
        and t["gravity_analyze_s"] > 0
        and t["model_s"] > 0
        and t["dynamic_analyze_s"] + t["gravity_analyze_s"] <= t["history_s"]
        and t["model_s"] + t["history_s"] <= wall,
        "invalid OpenSees timing or steps",
    )
    # Legacy records used UmfPack with RCM and did not measure process CPU time.
    trial["system"] = record["system"]
    trial["numberer"] = record.get("numberer", "RCM")
    trial["threads"] = record.get("threads")
    if (
        any(k in record for k in ("threads", "numberer"))
        or "history_cpu_s" in t
        or record["system"] != "UmfPack"
    ):
        cpu = t.get("history_cpu_s", 0)
        require(
            record.get("numberer") in ("RCM", "Plain")
            and type(trial["threads"]) is int
            and trial["threads"] > 0
            and math.isfinite(cpu)
            and cpu > 0,
            "invalid OpenSees thread, numbering or CPU time",
        )
        trial["mean_cpu_cores"] = cpu / t["history_s"]
    response = record["response"]
    data = json.dumps(response, sort_keys=True, allow_nan=False).encode()
    trial["response_sha256"] = hashlib.sha256(data).hexdigest()
    return trial, response


def fast_trials(folder, experiment, solver, suite, references):
    trials = [r for r in experiment["runs"] if r["solver"] == solver]
    require(trials, f"missing {solver} trials")
    expected = json.loads(suite.read_bytes())
    data = expected["cases"][0]["input"]
    data.update(newton=experiment["newton"], linear_solver=solver.removeprefix("cuda_"))
    hashes = set()
    times = []
    for i, trial in enumerate(trials):
        directory = folder / f"run-{i}-{solver}"
        path = directory.with_suffix(".json")
        require(
            digest(path) == trial["suite_sha256"] and read(path) == expected,
            f"different Fast-FEA input in {path}",
        )
        output = directory / "case-0000.json"
        require(digest(output) == trial["case_file_sha256"], f"changed Fast-FEA output in {output}")
        result = read(output)
        require(
            result["linear_solver"] == solver
            and result["newton"] == experiment["newton"]
            and result["profile"] is None
            and result["dynamic_factorizations"] == trial["factors"]
            and "full_retry" not in (result["gpu"] or {}),
            "wrong Fast-FEA method or retry",
        )
        hashes.add(response_hash(result))
        wall = trial["solver_wall_s"]
        require(math.isfinite(wall) and 0 < wall <= trial["checked_wall_s"], "invalid process time")
        times.append(wall)
    usage = {}
    if any("host_cpu_s" in r for r in trials):
        cpu = [r.get("host_cpu_s", -1) for r in trials]
        require(all(math.isfinite(v) and v >= 0 for v in cpu), "invalid Fast-FEA CPU time")
        usage = {
            "affinity": experiment["affinity"],
            "host_cpu_s": cpu,
            "mean_cpu_cores": [v / w for v, w in zip(cpu, times, strict=True)],
        }
    # The hash includes the complete history, step log, cutbacks and factor count.
    # Check every distinct OpenSees reference against this common numerical result.
    require(len(hashes) == 1, f"inconsistent {solver} histories")
    errors = [
        check(result, ref, len(data["ground_xy_m_s2"]), data["dt_s"]) for ref in references.values()
    ]
    return {
        "solver": solver,
        "newton": experiment["newton"],
        **usage,
        "wall_s": times,
        "median_wall_s": statistics.median(times),
        "response_sha256": hashes.pop(),
        "corrections": sum(step["corrections"] for step in result["accepted"]),
        "factors": result["dynamic_factorizations"],
        "worst": max(errors, key=lambda e: e["normalized_error"]),
    }


def compare(experiments, opensees_runs):
    primary = experiments[0]
    model = primary / "model.json"
    suite = primary / "run-0-cuda_sparse.json"
    (case,) = read(suite)["cases"]
    data = case["input"]
    require(
        case["kind"] == "history"
        and data.get("subdivisions", 1) == 1
        and data["profile"] is False
        and data["equilibrium_rtol"] == 1e-12,
        "expected one unprofiled scale.py history without subdivisions",
    )
    require(
        opensees_runs and len({p.resolve() for p in opensees_runs}) == len(opensees_runs),
        "missing or duplicate OpenSees runs",
    )
    ops = []
    references = {}
    for folder in opensees_runs:
        trial, response = reference(folder, model, suite, case)
        references[trial["response_sha256"]] = response
        ops.append(trial)
    require(len({t["opensees"] for t in ops}) == 1, "mixed OpenSees versions")
    require(
        len({(t["system"], t["numberer"], t["threads"], tuple(t["affinity"] or [])) for t in ops})
        == 1,
        "mixed OpenSees solvers, numberers, threads or affinity",
    )
    medians = {}
    for name in ALGORITHMS:
        times = [r["wall_s"] for r in ops if r["algorithm"] == name]
        if times:
            require(
                len({r["max_iterations"] for r in ops if r["algorithm"] == name}) == 1,
                "mixed OpenSees iteration limits",
            )
            medians[name] = statistics.median(times)
    fast = []
    sources = {}
    original = read(primary / "results.json")
    for folder in experiments:
        path = folder / "results.json"
        exp = read(path)
        require(
            digest(folder / "model.json") == exp["model_sha256"] == digest(model)
            and exp["binary_sha256"] == original["binary_sha256"]
            and exp["reference_sha256"] == original["reference_sha256"]
            and exp["newton"] in ("full", "modified")
            and exp["newton"] not in sources,
            "mismatched or duplicate experiment",
        )
        sources[exp["newton"]] = digest(path)
        cpu = exp.get("cpu_control", "condensed")
        require(cpu in ("condensed", "elastic_condensed"), "unknown CPU control")
        solvers = [cpu, "cuda_sparse"]
        if cpu == "condensed" and any(r["solver"] == "elastic_condensed" for r in exp["runs"]):
            solvers.append("elastic_condensed")
        for solver in solvers:
            result = fast_trials(folder, exp, solver, suite, references)
            result["opensees_over_fast_fea"] = {
                k: t / result["median_wall_s"] for k, t in medians.items()
            }
            fast.append(result)
    return {
        "case": case["id"],
        "equations": original["equations"],
        "steps": len(data["ground_xy_m_s2"]) - 1,
        "dt_s": data["dt_s"],
        "model_sha256": digest(model),
        "suite_sha256": digest(suite),
        "binary_sha256": original["binary_sha256"],
        "experiment_sha256": sources,
        "archive_response_sha256": original["reference_sha256"],
        "opensees": ops,
        "opensees_median_wall_s": medians,
        "fast_fea": fast,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        type=Path,
        nargs="+",
        required=True,
        help="One or both Newton variants from scale.py --compare-active or --compare-elastic",
    )
    parser.add_argument("--out", type=Path, required=True)
    config = parser.add_mutually_exclusive_group()
    config.add_argument("--reuse", nargs="+", type=Path, help="Replay saved OpenSees trials")
    config.add_argument("--algorithm", choices=ALGORITHMS, nargs="+", default=["Newton"])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, help="OpenSees transient limit (default 30)")
    parser.add_argument(
        "--threads", type=int, help="Set OpenSees and math library thread limits in the child"
    )
    parser.add_argument("--system", choices=["UmfPack", "SuperLU"])
    parser.add_argument("--numberer", choices=["RCM", "Plain"])
    args = parser.parse_args()
    require(
        not args.reuse or all(x is None for x in (args.system, args.numberer, args.threads)),
        "only set solver or thread options for new trials",
    )
    require(args.threads is None or args.threads > 0, "threads must be positive")
    require(
        args.max_iterations is None or (not args.reuse and args.max_iterations > 0),
        "only set a positive iteration limit for new trials",
    )
    require(args.repeat > 0 and (not args.reuse or args.repeat == 1), "invalid repeat count")
    args.out.mkdir(parents=True, exist_ok=False)
    trials = args.reuse or []
    if not args.reuse:
        source = args.experiment[0]
        for i in range(args.repeat):
            order = reversed(args.algorithm) if i % 2 else args.algorithm
            for name in order:
                folder = args.out / f"{name}-{i}"
                run(
                    source / "model.json",
                    source / "run-0-cuda_sparse.json",
                    name,
                    folder,
                    args.max_iterations or 30,
                    threads=args.threads,
                    system=args.system or "UmfPack",
                    numberer=args.numberer or "RCM",
                )
                trials.append(folder)
    save(args.out / "comparison.json", compare(args.experiment, trials))
    print(args.out / "comparison.json")


if __name__ == "__main__":
    main()
