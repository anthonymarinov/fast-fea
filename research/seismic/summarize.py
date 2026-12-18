"""Summarize frame_probe timings and separate py-spy native profiles."""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

BUCKETS = {
    "fiber_trial": "FiberSection3d::setTrialSectionDeformation",
    "shell_force_tangent": "ShellMITC4::formResidAndTangent",
    "sparse_solve": "UmfpackGenLinSolver::solve",
    "matrix_assembly": "UmfpackGenLinSOE::addA",
}


def profile(filename):
    counts = Counter()
    for line in filename.read_text().splitlines():
        stack, count = line.rsplit(" ", 1)
        if "DirectIntegrationAnalysis::analyze " not in stack:
            continue
        matches = [key for key, symbol in BUCKETS.items() if symbol in stack]
        if len(matches) > 1:
            raise ValueError(f"overlapping categories: {matches}")
        counts[matches[0] if matches else "other"] += int(count)
    if not all(counts[key] for key in BUCKETS):
        raise ValueError(f"missing symbols in {filename}, check native profiling support")
    return {"samples": counts.total(), "by_stack": dict(sorted(counts.items()))}


def summarize(directory):
    samples = [json.loads(row) for row in (directory / "runs.jsonl").read_text().splitlines()]
    result = []
    for d in (1, 3):
        mesh = {"divisions": d, "newton_profile": profile(directory / f"frame{d}.raw")}
        for algorithm in ("Newton", "ModifiedNewton"):
            matches = [
                r.copy() for r in samples if r["divisions"] == d and r["algorithm"] == algorithm
            ]
            times = [r.pop("transient_wall_s") for r in matches]
            if len(times) != 3 or any(r != matches[0] for r in matches):
                raise ValueError(f"expected three repeatable runs for {d}, {algorithm}")
            mesh[algorithm] = {**matches[0], "times_s": times, "median_s": statistics.median(times)}
        result.append(mesh)
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
