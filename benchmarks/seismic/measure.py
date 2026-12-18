"""Time checked copies of the nonlinear S1 pulse and profile separate runs."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import time
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = HERE / "s1-nonlinear.json"
SUITE = HERE / "s1-nonlinear-suite.json"
REFERENCE = ROOT / "tests/reference/seismic/s1-nonlinear.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(record, reference, samples, dt, subdivisions=1):
    history = record["history"]
    expected_steps = (samples - 1) * subdivisions
    require(
        record["steps"] == len(record["accepted"]) == expected_steps and not record["cutbacks"],
        "unexpected step grid",
    )
    for i, step in enumerate(record["accepted"], 1):
        require(
            step["dt_s"] == dt / subdivisions
            and step["time_s"] == (i / subdivisions) * dt
            and math.isfinite(step["residual_inf"]),
            f"incorrect accepted step {i}",
        )
    require(history["time_s"] == [dt * i for i in range(samples)], "incorrect reporting times")
    require(len(history["energy"]) == samples, "incomplete work ledger")
    fields = {"balance_j", "input_j", "internal_work_j", "damping_j", "kinetic_j"}
    for entry in history["energy"]:
        require(fields <= entry.keys(), "missing work component")
        require(all(math.isfinite(x) for x in entry.values()), "nonfinite work ledger")
        balance = (
            entry["input_j"] - entry["internal_work_j"] - entry["damping_j"] - entry["kinetic_j"]
        )
        require(abs(entry["balance_j"]) <= 1e-5 and abs(balance) <= 1e-5, "work imbalance")
    for key in ("joints", "story_shears", "springs"):
        require(history[key].keys() == reference[key].keys(), f"{key} channel mismatch")
    require(len(history["drifts"]) == len(reference["drifts"]), "drift channel mismatch")
    errors = {}

    def compare(name, actual, expected, absolute, floor, width=2):
        require(len(actual) == len(expected) == samples, f"{name} sample count")
        require(len(actual[0]) == len(expected[0]) == width, f"{name} component count")
        for i, (a, b) in enumerate(
            zip(zip(*actual, strict=True), zip(*expected, strict=True), strict=True)
        ):
            diff = [x - y for x, y in zip(a, b, strict=True)]
            scale = max(math.sqrt(sum(x * x for x in b)), math.sqrt(samples) * floor)
            error = math.sqrt(sum(x * x for x in diff)) / scale
            if not all(abs(x) <= absolute for x in diff):
                k = next(j for j, x in enumerate(diff) if not abs(x) <= absolute)
                raise ValueError(
                    f"{name}.{i} absolute error {abs(diff[k]):.8g} exceeds {absolute} "
                    f"at sample {k} ({k * dt:g} s)"
                )
            require(error <= 1e-4, f"{name}.{i} normalized error")
            errors[f"{name}.{i}"] = error

    for name, joint in reference["joints"].items():
        for key, tol, width in [("u", 1e-10, 6), ("absolute_xy_m_s2", 1e-8, 2)]:
            compare(
                f"{name}.{key}", history["joints"][name][key], joint[key], tol, tol * 1e4, width
            )
    for i, ref in enumerate(reference["drifts"]):
        compare(f"drift.{i}", history["drifts"][i]["xy"], ref, 1e-10, 1e-6)
    for name, ref in reference["story_shears"].items():
        compare(name, history["story_shears"][name]["xy_n"], ref, 1e-4, 1.0)
    for name, pairs in reference["springs"].items():
        hinge = history["springs"][name]
        require(all(len(pair) == 2 for pair in pairs), f"{name} hinge component count")
        work = hinge["dissipated_j"]
        require(
            len(work) == samples
            and work[0] == 0
            and all(math.isfinite(b) and a <= b for a, b in pairwise(work)),
            f"{name} invalid dissipation",
        )
        for j, (key, tol) in enumerate([("rotation_rad", 1e-10), ("moment_nm", 1e-4)]):
            compare(
                f"{name}.{key}",
                [[x] for x in hinge[key]],
                [[r[j]] for r in pairs],
                tol,
                tol * 1e4,
                1,
            )
    worst = max(errors, key=errors.get)
    return {"channel": worst, "normalized_error": errors[worst]}


def measure(args, directory, newton, solver, profile, reference):
    suite = json.loads(SUITE.read_text())
    case = suite["cases"][0]
    data = case["input"]
    data.update(newton=newton, profile=profile, linear_solver=solver)
    suite["cases"] = [dict(case, id=f"copy-{i}") for i in range(args.copies)]
    path = directory.with_suffix(".json")
    path.write_text(json.dumps(suite))
    start = time.perf_counter()
    subprocess.run(
        [
            args.binary,
            "--analysis",
            "structure",
            "--model",
            MODEL,
            "--suite",
            path,
            "--threads",
            str(args.threads),
            "--out",
            directory,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    elapsed = time.perf_counter() - start
    manifest = json.loads((directory / "manifest.json").read_text())
    require(manifest["failed"] == 0 and manifest["backend"] == "cpu", "invalid manifest")
    checks = []
    for status, request in zip(manifest["cases"], suite["cases"], strict=True):
        require(
            status["id"] == request["id"] and status["status"] == "ok", "missing or failed record"
        )
        r = json.loads((directory / status["file"]).read_text())
        require(r["newton"] == newton and r["linear_solver"] == solver, "unexpected strategy")
        error = check(r, reference, len(data["ground_xy_m_s2"]), data["dt_s"])
        checks.append(
            {
                "error": error,
                "corrections": sum(s["corrections"] for s in r["accepted"]),
                "factors": r["dynamic_factorizations"],
                "profile": r["profile"],
            }
        )
    checked = time.perf_counter() - start
    require(all(c["error"] == checks[0]["error"] for c in checks), "inconsistent repeated pulse")
    result = {
        "newton": newton,
        "linear_solver": solver,
        "workers": manifest["workers"],
        "solver_wall_s": elapsed,
        "checked_wall_s": checked,
        "slowest_s": max(s["elapsed_s"] for s in manifest["cases"]),
        "corrections_per_record": checks[0]["corrections"],
        "factors_per_record": checks[0]["factors"],
        "worst": checks[0]["error"],
    }
    if profile:
        result["phase_median_s"] = {
            key: statistics.median(r["profile"][key] for r in checks)
            for key in checks[0]["profile"]
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    require(min(args.copies, args.threads, args.repeat) > 0, "expected positive arguments")
    args.out.mkdir(exist_ok=False, parents=True)
    reference = json.loads(REFERENCE.read_text())["cases"]["pulse"]
    results = {
        "copies": args.copies,
        "platform": platform.platform(),
        "sha256": {
            key: hashlib.sha256(p.read_bytes()).hexdigest()
            for key, p in [
                ("model", MODEL),
                ("suite", SUITE),
                ("reference", REFERENCE),
                ("binary", args.binary),
            ]
        },
        "runs": [],
        "profiles": [],
    }
    strategies = [
        (method, solver) for solver in ("sparse", "dense") for method in ("full", "modified")
    ]
    for i in range(args.repeat):
        for method, solver in strategies:
            result = measure(
                args, args.out / f"run-{i}-{method}-{solver}", method, solver, False, reference
            )
            results["runs"].append(result)
        strategies.append(strategies.pop(0))
    for method, solver in strategies:
        results["profiles"].append(
            measure(args, args.out / f"profile-{method}-{solver}", method, solver, True, reference)
        )
    report = args.out / "results.json"
    report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
