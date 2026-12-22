"""Time independent OpenSees processes for a checked throughput.py CUDA comparison."""

import argparse
import hashlib
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from measure import check, require
from opensees_compare import launch, read, record_trial, reference, save
from suite_profile import digest, read_cases, verify_trials


def compare(experiment, out, workers):
    model = experiment / "model.json"
    suite = experiment / "cuda-suite.json"
    results = experiment / "results.json"
    data = read(results)
    require(
        digest(model) == data["model_sha256"] and digest(suite) == data["cuda_suite_sha256"],
        "changed throughput inputs",
    )
    deck = read(suite)
    cases = deck["cases"]
    require(
        len(cases) == data["motions"]
        and 0 < workers <= len(cases)
        and len({c["id"] for c in cases}) == len(cases),
        "invalid suite or workers",
    )
    # Validate all trial bytes and require identical numerical histories
    # before using a single replay for comparison with the new reference.
    audit = verify_trials(experiment, data, cases, workers, "cuda")
    trials = [
        r
        for r in data["runs"]
        if r["workers"] == workers and r["backend"] == "cuda" and r["build"] == "current"
    ]
    times = [r["solver_wall_s"] for r in trials]
    require(
        all(0 < r["solver_wall_s"] <= r["checked_wall_s"] for r in trials), "invalid process time"
    )
    inputs = []
    out.mkdir(parents=True, exist_ok=False)
    for i, case in enumerate(cases):
        path = out / f"case-{i:04d}.json"
        save(path, {**deck, "cases": [case]})
        inputs.append((model, path, "Newton", out / f"run-{i}", 30))
    # Each child has a private OpenSees domain. Time the entire group,
    # including queueing and termination. Leave all validation outside.
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(launch, *args, threads=1) for args in inputs]
        elapsed = [f.result() for f in futures]
    wall = time.perf_counter() - start

    ops, responses, errors = [], {}, []
    records = read_cases(
        experiment / f"run-0-cuda-{workers}", cases, workers, "cuda", trials[0]["case_file_sha256"]
    )
    for args, duration, case, record in zip(inputs, elapsed, cases, records, strict=True):
        _, path, name, folder, _ = args
        record_trial(model, path, name, folder, duration)
        trial, response = reference(folder, model, path, case)
        require(
            trial["algorithm"] == "Newton"
            and trial["max_iterations"] == 30
            and trial["system"] == "UmfPack"
            and trial["numberer"] == "RCM"
            and trial["threads"] == 1,
            "wrong OpenSees solver",
        )
        ops.append({"id": case["id"], **trial})
        responses[case["id"]] = response
        motion = case["input"]
        err = check(record, response, len(motion["ground_xy_m_s2"]), motion["dt_s"])
        errors.append({"id": case["id"], **err})
    require(len({trial["opensees"] for trial in ops}) == 1, "mixed OpenSees versions")
    sha = hashlib.sha256(
        json.dumps(responses, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return {
        "experiment_sha256": digest(results),
        "archive_response_sha256": data["reference_sha256"],
        "opensees_response_sha256": sha,
        "motions": len(cases),
        "workers": workers,
        "opensees_wall_s": wall,
        "opensees": ops,
        "fast_fea": audit,
        "fast_fea_wall_s": times,
        "fast_fea_median_wall_s": statistics.median(times),
        "opensees_over_fast_fea": wall / statistics.median(times),
        "worst": max(errors, key=lambda e: e["normalized_error"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        type=Path,
        required=True,
        help="throughput.py --cuda-solver sparse with both builds",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    report = compare(args.experiment, args.out, args.workers)
    save(args.out / "comparison.json", report)
    print(args.out / "comparison.json")


if __name__ == "__main__":
    main()
