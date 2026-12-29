"""Paired CUDA profiles for a tower with 560 deteriorating hinges."""

import argparse
from pathlib import Path
from statistics import median

import cyclic_tower
import residual_benchmark as profiles
from measure import HERE, require
from opensees_compare import read, save
from study import experiment
from suite_profile import digest

RESULT = HERE / "results/hinge-profile.json"
ARCHIVE = HERE / "results/tower-cyclic.json"
SUITE = "8a338d2626b84430f4a6ba44dc57ce020570150feba5ea0dff7b99609c9ddf98"


def verify(result, before, after, runs):
    cyclic_tower.verify_pair(runs, after)
    control = runs["final"]["cuda"]
    require(
        result["model_sha256"] == control["model_sha256"]
        and result["steps"] == 200
        and result["start_index"] == 431
        and result["order"] == list(profiles.ORDER)
        and before != after,
        "wrong paired tower workload",
    )
    profiles.verify_trials(result, before, after, paired=True)
    for build in ("before", "after"):
        for r in result[build]:
            state = r["comparison"]["max_state_difference"]
            require(
                0 <= state["dissipated_j"] <= 1e-7
                and 0 <= state["cumulative_plastic_rad"] <= 1e-11,
                "changed paired hinge state",
            )
            n = r["reduced_factorizations"]
            pairs = r["hinge_factorizations"]
            require(
                r["suite_sha256"] == SUITE
                and r["yielded"] == control["yielded"]
                and r["corrections"] == control["corrections"]
                and r["fallbacks"] == 0
                and (0 < pairs <= n if build == "after" else pairs == 0)
                and 0 < r["reduced_rows_max"] <= 2 * control["yielded"]
                and r["reduced_rows_max"] <= r["reduced_rows_total"] <= n * r["reduced_rows_max"],
                "invalid paired update counts",
            )
    a, b = result["before"][0], result["after"][0]
    require(
        a["reduced_factorizations"] == b["reduced_factorizations"]
        and a["reduced_rows_max"] == 2 * b["reduced_rows_max"]
        and a["reduced_rows_total"] > b["reduced_rows_total"],
        "expected fewer reduced rows",
    )
    for build in ("before", "after"):
        for key in (
            "hinge_factorizations",
            "reduced_factorizations",
            "reduced_rows_max",
            "reduced_rows_total",
        ):
            require(len({r[key] for r in result[build]}) == 1, "inconsistent update counts")


def summary(data, runs):
    report = read(RESULT)
    verify(report, read(ARCHIVE)["binary_sha256"], data["binary_sha256"], runs)
    before, after = (median(r["wall_s"] for r in report[b]) for b in ("before", "after"))
    return (
        f"[Pairing the rotations at each hinge](benchmarks/seismic/PAIRS.md) cut median hybrid CUDA time "
        f"from **{before:.2f} s to {after:.2f} s** ({1 - after / before:.1%} less time) "
        "in a separate 200-step tower test with deterioration. Three instrumented launches per build "
        "used the same excitation from rest. The largest reduced solve fell from "
        f"{report['before'][0]['reduced_rows_max']:,} to {report['after'][0]['reduced_rows_max']:,} equations."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="regular tower directory")
    p.add_argument("folder", type=Path, help="completed cyclic_tower.py directory")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    root = args.folder
    runs = read(root / "cyclic-tower.json")
    deck = profiles.segment(read(args.source / "suite.json"))
    if not args.collect:
        for i, build in enumerate(profiles.ORDER):
            experiment(root, deck, getattr(args, build), "cuda", 1, f"profile-{i}")
    result = profiles.collect(root, deck, check_state=True)
    verify(result, digest(args.before), digest(args.after), runs)
    save(root / "hinge-profile.json", result)
