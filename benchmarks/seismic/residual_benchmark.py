"""Paired, instrumented tower replays. These start from rest, separate from the full run."""

import argparse
import copy
import math
from pathlib import Path
from statistics import median

from measure import HERE, check, require
from opensees_compare import read, save
from study import describe, experiment, target, trial
from suite_profile import digest, response_hash
from tower_audit import audit, validate

ARCHIVE = HERE / "results/tower-device.json"
RESULT = HERE / "results/cyclic-profile.json"
ORDER = ("before", "after", "after", "before", "before", "after")
TIMERS = ("residual_s", "assemble_s", "factor_s", "solve_check_s", "linear_check_s", "recover_s")


def segment(suite):
    deck = copy.deepcopy(suite)
    data = deck["cases"][0]["input"]
    xy = data["ground_xy_m_s2"]
    require(len(xy) == 3000 and data["dt_s"] == 0.01, "expected complete Northridge pair")
    data.update(ground_xy_m_s2=[[0.0, 0.0]] + xy[431:631], profile=True)
    return deck


def compare_state(reference, actual, samples):
    """Compare path-dependent state, including unloading, at every reported instant."""
    require(reference.keys() == actual.keys() and reference, "changed spring set")
    limits = {"dissipated_j": 1e-7, "cumulative_plastic_rad": 1e-11}
    worst = dict.fromkeys(limits, 0.0)
    for name, left in reference.items():
        right = actual[name]
        require(left["first_yield_s"] == right["first_yield_s"], "changed first yield")
        for key, absolute in limits.items():
            require(len(left[key]) == len(right[key]) == samples, "missing hinge state")
            for a, b in zip(left[key], right[key], strict=True):
                require(
                    math.isfinite(a)
                    and math.isfinite(b)
                    and math.isclose(a, b, rel_tol=1e-7, abs_tol=absolute),
                    "changed hinge state",
                )
                worst[key] = max(worst[key], abs(a - b))
    return worst


def collect(root, deck, *, check_state=False):
    model = read(root / "model.json")
    data = deck["cases"][0]["input"]
    result = {
        "model_sha256": digest(root / "model.json"),
        "start_index": 431,
        "steps": 200,
        "order": list(ORDER),
        "before": [],
        "after": [],
    }
    expected = None
    initial = None
    for i, build in enumerate(ORDER):
        meta, records = trial(root, deck, "cuda", 1, f"profile-{i}")
        (r,) = records
        if expected is None:
            expected = target(r["history"])
        comparison = check(r, expected, 201, 0.01)
        if check_state:
            springs = r["history"]["springs"]
            if initial is None:
                initial = springs
            comparison["max_state_difference"] = compare_state(initial, springs, 201)
        ch = describe(r["history"])
        errors = audit(model, data, r["history"])
        validate(errors, ch["peak_base_n"])
        p = r["profile"]
        gpu = r["gpu"]
        result[build].append(
            dict(
                **meta,
                response_sha256=response_hash(r),
                comparison=comparison,
                audit=errors,
                **ch,
                corrections=sum(t["corrections"] for t in r["accepted"]),
                fallbacks=p["initial_stress_fallbacks"],
                evaluations=p["residual_evaluations"],
                device_evaluations=gpu.get("equilibrium_evaluations", 0),
                resident_loads=gpu.get("resident_loads", 0),
                upload_bytes=gpu["host_to_device_bytes"],
                download_bytes=gpu["device_to_host_bytes"],
                **{k: p[k] for k in TIMERS},
                **{
                    k: gpu.get(k, 0)
                    for k in (
                        "reduced_rows_max",
                        "reduced_rows_total",
                        "hinge_factorizations",
                        "reduced_factorizations",
                    )
                },
            )
        )
    return result


def verify(result, old, current, *, local_baseline=None):
    require(
        result["model_sha256"] == old["giant"]["model_sha256"] == current["giant"]["model_sha256"]
        and result["order"] == list(ORDER)
        and result["start_index"] == 431
        and result["steps"] == 200,
        "wrong profile workload",
    )
    baseline = local_baseline or old["binary_sha256"]
    require(baseline != current["binary_sha256"], "same build")
    for case in ("giant", "peak"):
        for backend in ("cpu", "cuda"):
            require(
                old[case][backend]["suite_sha256"] == current[case][backend]["suite_sha256"],
                "tower deck changed",
            )
        require(
            current[case]["cuda"]["gpu"]["equilibrium_evaluations"] >= current[case]["steps"],
            "missing device residuals",
        )
    verify_trials(result, baseline, current["binary_sha256"], paired=False)


def verify_trials(result, baseline, candidate, *, paired):
    """Check common instrumentation, with resident loads on both builds for hinge pairs."""
    hashes = set()
    responses = set()
    for build, binary in (("before", baseline), ("after", candidate)):
        runs = result[build]
        require(
            len(runs) == 3 and len({r["response_sha256"] for r in runs}) == 1,
            "missing runs or nondeterministic response",
        )
        for r in runs:
            hashes.add(r["suite_sha256"])
            responses.add(r["response_sha256"])
            require(
                r["binary_sha256"] == binary
                and r["model_sha256"] == result["model_sha256"]
                and r["workers"] == 1
                and r["equations"] == 101150
                and 0 < r["yielded"] <= 560,
                "wrong executable or model",
            )
            require(
                0 <= r["comparison"]["normalized_error"] <= 1e-4
                and r["evaluations"] == 200 + r["corrections"]
                and 0 <= r["fallbacks"] <= 200
                and r["device_evaluations"] == r["evaluations"]
                and r["upload_bytes"] > 0
                and r["download_bytes"] > 0
                and (
                    0 < r["resident_loads"] <= r["corrections"]
                    if paired or build == "after"
                    else r["resident_loads"] == 0
                ),
                "wrong comparison or residual count",
            )
            require(
                0 < r["wall_s"] < math.inf and all(0 < r[k] < r["wall_s"] for k in TIMERS),
                "invalid profile time",
            )
            validate(r["audit"], r["peak_base_n"])
    require(len(hashes) == 1, "different profile suites")
    if not paired:
        require(len(responses) == 1, "changed numerical output between builds")


def summary(current):
    old = read(ARCHIVE)
    profiles = read(RESULT)
    verify(profiles, old, current)

    def times(field):
        return [median(r[field] for r in profiles[build]) for build in ("before", "after")]

    before, after = times("wall_s")
    uploads, downloads = times("upload_bytes"), times("download_bytes")
    change = 1 - (uploads[1] + downloads[1]) / (uploads[0] + downloads[0])
    return (
        f"The [CUDA residual transfer study](benchmarks/seismic/RESIDENT.md) measured **{change:.1%} less host–device traffic** on a separate 200-step excitation from rest. "
        f"Median process time went from {before:.2f} s to {after:.2f} s across three instrumented runs per build. "
        "The timing ranges overlapped. All six numerical response hashes matched."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="tower folder created by study.py")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    root = args.folder
    current = read(root.parent / "study.json")
    baseline = digest(args.before)
    require(
        digest(args.after) == current["binary_sha256"] != baseline, "wrong or identical executables"
    )
    require(digest(root / "model.json") == current["giant"]["model_sha256"], "wrong tower model")
    deck = segment(read(root / "suite.json"))
    for i, build in enumerate(ORDER):
        experiment(root, deck, getattr(args, build), "cuda", 1, f"profile-{i}")
    result = collect(root, deck)
    verify(result, read(ARCHIVE), current, local_baseline=baseline)
    save(root / "residual.json", result)
