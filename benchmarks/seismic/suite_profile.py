"""Replay a checked throughput.py comparison with separate GPU memory and setup measurements."""

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

from measure import ROOT, require
from memory import sample_process
from throughput import sharing


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_cases(folder, cases, workers, backend, file_hashes=None, *, newton="modified"):
    manifest = json.loads((folder / "manifest.json").read_text())
    require(
        manifest["failed"] == 0
        and manifest["workers"] == workers
        and manifest["backend"] == backend,
        f"wrong manifest in {folder}",
    )
    if file_hashes is not None:
        require(len(file_hashes) == len(cases), f"incomplete output hashes in {folder}")
    for i, (status, case) in enumerate(zip(manifest["cases"], cases, strict=True)):
        require(status["status"] == "ok" and status["id"] == case["id"], "wrong case")
        path = folder / status["file"]
        payload = path.read_bytes()
        if file_hashes is not None:
            require(
                hashlib.sha256(payload).hexdigest() == file_hashes[i], f"changed output in {path}"
            )
        try:
            record = json.loads(payload)
        except ValueError as exc:
            raise ValueError(f"invalid JSON in {path}: {exc}") from exc
        require(
            record["linear_solver"]
            == (
                "cuda_sparse"
                if backend == "cuda"
                else case.get("input", {}).get("linear_solver", "condensed")
            )
            and record["newton"] == newton,
            "wrong solver",
        )
        if backend == "cuda":
            require("full_retry" not in record["gpu"], "dense retry")
        yield record


def response_hash(record):
    # Compare numerical outputs only. Work assignment and therefore the
    # identity of the cache builder can change between processes.
    keys = ["history", "accepted", "cutbacks", "steps", "dynamic_factorizations"]
    payload = {key: record[key] for key in keys}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_trials(experiment, data, cases, workers, backend, *, builds=("baseline", "current")):
    paths = []
    for build in builds:
        prefix = "baseline-" if build == "baseline" else ""
        trials = [
            r
            for r in data["runs"]
            if r["build"] == build and r["backend"] == backend and r["workers"] == workers
        ]
        require(trials, f"missing {build} trials for {workers} {backend} workers")
        for i, trial in enumerate(trials):
            path = experiment / f"{prefix}run-{i}-{backend}-{workers}"
            paths.append((path, trial.get("case_file_sha256")))
    if any(hashes is not None for _, hashes in paths):
        require(all(hashes is not None for _, hashes in paths), "missing trial output hashes")
    expected = None
    for path, file_hashes in paths:
        records = read_cases(path, cases, workers, backend, file_hashes)
        hashes = [response_hash(r) for r in records]
        if expected is None:
            expected = hashes
        require(hashes == expected, f"response differs in {path}")
    return {"processes": len(paths), "response_sha256": expected}


def admission(manifest, requested, budget):
    """Audit the estimate independently of polling or a particular GPU."""
    workers = manifest["workers"]
    plan = manifest.get("cuda_memory")
    if budget is None:
        require(plan is None and workers == requested, "unexpected admission decision")
        return workers
    require(plan is not None, "missing CUDA memory plan")
    shared = plan["shared_bytes"]
    private = plan["per_worker_bytes"]
    usable = plan["usable_bytes"]
    require(
        plan["budget_bytes"] == budget * 2**20
        and 0 < usable <= min(plan["budget_bytes"], plan["free_after_context_bytes"])
        and shared >= 0
        and private > 0
        and plan["requested_workers"] == requested,
        "incorrect memory budget",
    )
    require(
        0 < workers == plan["workers"] == min(requested, (usable - shared) // private)
        and plan["estimated_bytes"] == shared + workers * private,
        "incorrect worker limit",
    )
    return workers


def replay(args, binary, label, cases, expected, requested, budget=None, *, compact=False):
    folder = args.out / label
    samples = sample_process(
        [
            binary,
            "--analysis",
            "structure",
            "--backend",
            "cuda",
            "--threads",
            str(requested),
            *(["--cuda-memory-mib", str(budget)] if budget is not None else []),
            "--model",
            args.experiment / "model.json",
            "--suite",
            args.out / "profile.json",
            "--out",
            folder,
        ],
        label,
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    workers = admission(manifest, requested, budget)
    records = list(read_cases(folder, cases, workers, "cuda"))
    require([response_hash(r) for r in records] == expected, f"response differs for {label}")
    reuse = sum(r["gpu"]["workspace_reused"] for r in records)
    require(reuse >= len(records) - workers, "unexpected workspace reallocation")
    report = sharing(records, "cuda_sparse")
    report.update(
        build=label,
        workers=workers,
        workspace_reuses=reuse,
        workspace=manifest.get("cuda_workspace", "unreported"),
        max_observed_mib=max(mib for _, mib in samples),
        samples_s_mib=samples,
    )
    if budget is not None:
        report["cuda_memory"] = manifest["cuda_memory"]
    if compact:
        report["median_profile_s"] = {
            key: statistics.median(r["profile"][key] for r in records)
            for key in records[0]["profile"]
            if key.endswith("_s")
        }
    else:
        report["cases"] = [
            {
                "id": case["id"],
                "gravity_reused": r.get("gravity_reused", False),
                "profile": r["profile"],
                "gpu": r["gpu"],
            }
            for case, r in zip(cases, records, strict=True)
        ]
    # With one worker per motion all end-of-record workspaces are distinct
    # only if none of the workers took a second record.
    if len(records) == workers and not reuse:
        report["retained_bytes"] = sum(
            r["gpu"]["allocated_bytes"] + r["gpu"].get("cache_bytes_added", 0) for r in records
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument("--baseline-binary", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument(
        "--sweep", nargs="+", type=int, default=[], help="Additional worker counts to replay"
    )
    parser.add_argument(
        "--budgets-mib",
        nargs="+",
        type=int,
        default=[],
        help="Limit the current build at --workers",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.experiment / "results.json"
    data = json.loads(source.read_text())
    suite_path = args.experiment / "cuda-suite.json"
    for path, field in [
        (args.binary, "binary_sha256"),
        (args.baseline_binary, "baseline_sha256"),
        (args.experiment / "model.json", "model_sha256"),
        (suite_path, "cuda_suite_sha256"),
        (args.experiment / "cpu-suite.json", "suite_sha256"),
    ]:
        require(digest(path) == data[field], f"hash mismatch for {path}")
    suite = json.loads(suite_path.read_text())
    cases = suite["cases"]
    require(len(cases) == data["motions"], "wrong suite size")
    counts = [args.workers, *args.sweep]
    require(
        len(set(counts)) == len(counts) and all(0 < w <= len(cases) for w in counts),
        "invalid worker counts",
    )
    require(
        len(set(args.budgets_mib)) == len(args.budgets_mib)
        and all(mib > 0 for mib in args.budgets_mib),
        "invalid memory budgets",
    )
    cpu_cases = json.loads((args.experiment / "cpu-suite.json").read_text())["cases"]
    trials = {
        backend: verify_trials(
            args.experiment, data, cases if backend == "cuda" else cpu_cases, args.workers, backend
        )
        for backend in sorted({r["backend"] for r in data["runs"]})
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for case in cases:
        case["input"]["profile"] = True
    (args.out / "profile.json").write_text(json.dumps(suite))
    expected = trials["cuda"]["response_sha256"]
    builds = [("baseline", args.baseline_binary), ("current", args.binary)]
    profiles = [
        replay(args, binary, label, cases, expected, args.workers) for label, binary in builds
    ]
    sweep = [
        replay(args, binary, f"{label}-{w}", cases, expected, w, compact=True)
        for w in args.sweep
        for label, binary in builds
    ]
    for mib in args.budgets_mib:
        sweep.append(
            replay(
                args, args.binary, f"budget-{mib}", cases, expected, args.workers, mib, compact=True
            )
        )
    result = {
        "experiment_sha256": digest(source),
        "workers": args.workers,
        "inherited_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "sweep": sweep,
        "trials": trials,
        "profiles": profiles,
    }
    path = args.out / "suite-profile.json"
    path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
