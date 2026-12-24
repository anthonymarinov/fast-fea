"""Run or re-check large tower and multi-event comparisons. See TOWER.md."""

import argparse
import copy
import math
import subprocess
import time
from pathlib import Path

import events
import tower
from measure import check, require
from opensees_compare import read, reference, run, save
from parallel import fingerprint
from suite_profile import digest, read_cases
from tower_audit import audit, validate


def experiment(folder, suite, binary, backend, workers, label="final"):
    name = f"{label}-{backend}"
    deck = folder / (name + ".json")
    save(deck, suite)
    command = [
        binary,
        "--analysis",
        "structure",
        "--model",
        folder / "model.json",
        "--suite",
        deck,
        "--threads",
        str(workers),
        "--backend",
        backend,
        "--out",
        folder / name,
    ]
    if backend == "cuda":
        command.extend(["--cuda-memory-mib", "10000"])
    start = time.perf_counter()
    subprocess.run(command, check=True)
    record_run(folder, name, binary, time.perf_counter() - start)


def record_run(folder, name, binary, elapsed):
    manifest = folder / name / "manifest.json"
    record = {
        "wall_s": elapsed,
        "binary_sha256": digest(binary),
        "model_sha256": digest(folder / "model.json"),
        "manifest_sha256": digest(manifest),
        "suite_sha256": digest(folder / (name + ".json")),
        "output_sha256": [digest(folder / name / c["file"]) for c in read(manifest)["cases"]],
    }
    save(folder / (name + "-run.json"), record)


def trial(folder, suite, backend, workers, label="final"):
    name = f"{label}-{backend}"
    path = folder / name
    deck = folder / (name + ".json")
    manifest = read(path / "manifest.json")
    recorded = read(folder / (name + "-run.json"))
    elapsed = recorded["wall_s"]
    require(
        recorded["manifest_sha256"] == digest(path / "manifest.json")
        and recorded["model_sha256"] == digest(folder / "model.json")
        and recorded["suite_sha256"] == digest(deck),
        "changed inputs or manifest",
    )
    require(
        read(deck) == suite and 0 < manifest["elapsed_s"] <= elapsed < math.inf,
        "wrong input or timing",
    )
    require(
        manifest["failed"] == 0 and len(manifest["cases"]) == len(suite["cases"]),
        "failed or missing cases",
    )
    report = {k: manifest[k] for k in ["workers", "equations", "members", "joints", "entries"]}
    report.update(
        **recorded,
    )
    if backend == "cuda":
        report["planned_bytes"] = manifest["cuda_memory"]["estimated_bytes"]
    records = read_cases(
        path, suite["cases"], workers, backend, report["output_sha256"], newton="initial_stress"
    )
    return report, records


def describe(h):
    return {
        "yielded": sum(t["first_yield_s"] is not None for t in h["springs"].values()),
        "peak_drift": max(abs(x) for row in h["drifts"] for xy in row["xy"] for x in xy),
        "peak_base_n": max(abs(x) for xy in h["story_shears"]["story-1"]["xy_n"] for x in xy),
        "max_balance_j": max(abs(e["balance_j"]) for e in h["energy"]),
    }


def event_report(folder, model, suite):
    require(
        read(folder / "model.json") == model and read(folder / "suite.json") == suite,
        "changed frame or records",
    )
    ops = read(folder / "control.json")
    require(ops["workers"] == 4 and 0 < ops["wall_s"] < math.inf, "wrong control")
    result = {"opensees": ops, "model_sha256": digest(folder / "model.json"), "events": []}
    records = {}
    for backend in ("cpu", "cuda"):
        result[backend], records[backend] = trial(folder, suite, backend, 4)
    for case, control in zip(suite["cases"], ops["trials"], strict=True):
        key = case["id"]
        path = folder / (key + ".json")
        require(read(path) == {"version": 1, "cases": [case]}, "changed individual motion")
        meta, target = reference(folder / key, folder / "model.json", path, case)
        require(
            dict(meta, id=key) == control
            and meta["threads"] == 1
            and meta["algorithm"] == "Newton",
            "changed OpenSees control",
        )
        data = case["input"]
        count = len(data["ground_xy_m_s2"])
        item = {"id": key, "steps": count - 1, "dt_s": data["dt_s"]}
        for backend, stream in records.items():
            r = next(stream)
            item[backend] = dict(**describe(r["history"]), **check(r, target, count, data["dt_s"]))
        result["events"].append(item)
    return result


def target(h):
    return {
        "joints": h["joints"],
        "drifts": [d["xy"] for d in h["drifts"]],
        "story_shears": {k: d["xy_n"] for k, d in h["story_shears"].items()},
        "springs": {
            k: list(zip(d["rotation_rad"], d["moment_nm"], strict=True))
            for k, d in h["springs"].items()
        },
    }


def tower_suite(suite, backend):
    deck = copy.deepcopy(suite)
    deck["cases"][0]["input"]["linear_solver"] = (
        "elastic_condensed" if backend == "cpu" else "sparse"
    )
    return deck


def response(data, h):
    profile = []
    for i, floor in enumerate(data["watch"][:-1]):
        drift = h["drifts"][2 * i]["xy"]
        u = h["joints"][floor]["u"]
        profile.append(
            {
                "story": i + 1,
                "drift_xy": [max(abs(v[j]) for v in drift) for j in [0, 1]],
                "translation_xy_m": [max(abs(v[j]) for v in u) for j in [0, 1]],
            }
        )
    return dict(
        **describe(h),
        profile=profile,
        plastic_work_j=sum(r["dissipated_j"][-1] for r in h["springs"].values()),
        peak_abs_accel_m_s2=max(
            abs(x) for d in h["joints"].values() for v in d["absolute_xy_m_s2"] for x in v
        ),
    )


def tower_report(folder, model, suite, *, peak=False):
    require(read(folder / "model.json") == model, "wrong tower")
    label = "peak" if peak else "final"
    (case,) = suite["cases"]
    data = case["input"]
    samples = len(data["ground_xy_m_s2"])
    result = {
        "model_sha256": digest(folder / "model.json"),
        "steps": samples - 1,
        "dt_s": data["dt_s"],
    }
    if peak:
        require(read(folder / "peak.json") == suite, "changed reference pulse")
        result["opensees"], expected = reference(
            folder / "ops-peak", folder / "model.json", folder / "peak.json", case
        )
    for backend in ("cpu", "cuda"):
        report, records = trial(folder, tower_suite(suite, backend), backend, 1, label)
        (record,) = records
        h = record["history"]
        if backend == "cpu":
            result["response"] = response(data, h)
            if not peak:
                expected = target(h)
        # The full CPU history supplies the signed reference for CUDA.
        # Both still pass the same time grid and work ledger checks.
        comparison = check(record, expected, samples, data["dt_s"])
        if peak or backend == "cuda":
            report["comparison"] = dict(comparison, reference="OpenSees" if peak else "CPU")
        report["audit"] = audit(model, data, h)
        validate(report["audit"], result["response"]["peak_base_n"])
        require(describe(h)["yielded"] == result["response"]["yielded"], "yield count mismatch")
        report["corrections"] = sum(s["corrections"] for s in record["accepted"])
        report["max_corrections"] = max(s["corrections"] for s in record["accepted"])
        if backend == "cuda":
            report["gpu"] = record["gpu"]
        result[backend] = report
    return result


def modal_report(path):
    rows = read(path)
    for d, row in zip([1, 3, 6], rows, strict=True):
        require(
            row["divisions"] == d
            and row["model_hash"] == fingerprint(tower.generate(divisions=d)[0]),
            "changed modal model",
        )
        periods = row["period_s"]
        require(
            len(periods) == (24 if d == 6 else 3)
            and all(math.isfinite(x) and x > 0 for x in periods)
            and periods == sorted(periods, reverse=True),
            "incorrect periods",
        )
        fractions = row["effective_fraction_xy_rz"]
        require(
            len(fractions) == len(periods)
            and all(len(f) == 3 for f in fractions)
            and all(
                all(0 <= x <= 1 for x in v) and sum(v) <= 1 + 1e-8
                for v in zip(*fractions, strict=True)
            ),
            "invalid modal participation",
        )
    return rows


def refine_cape(root, model, batch, binary):
    """Repeat the difficult Cape Mendocino analysis on a 5 ms grid."""
    (case,) = [copy.deepcopy(c) for c in batch["cases"] if c["id"] == "ff-12132"]
    data = case["input"]
    data["ground_xy_m_s2"] = events.halve_step(data["ground_xy_m_s2"])
    data["dt_s"] /= 2
    deck = {"version": 1, "cases": [case]}
    key = case["id"]
    events.controls(root, model, deck, 1)
    path = root / (key + ".json")
    meta, expected = reference(root / key, root / "model.json", path, case)
    experiment(root, deck, binary, "cpu", 1)
    report, stream = trial(root, deck, "cpu", 1)
    (record,) = stream
    error = check(record, expected, len(data["ground_xy_m_s2"]), data["dt_s"])
    save(
        root / "refinement.json",
        {
            "opensees": meta,
            "cpu": report,
            "comparison": error,
            "response": describe(record["history"]),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing records.zip and sorted.zip")
    parser.add_argument("out", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("action", choices=["controls", "events", "tower", "refine", "collect"])
    args = parser.parse_args()
    records = events.motions(args.source)
    frame, batch = events.inputs(records)
    folder = args.out / "checked-ops"
    report = {"binary_sha256": digest(args.binary), "archives": [events.ORIGINAL, events.SORTED]}
    if args.action == "refine":
        refine_cape(args.out / "refined", frame, batch, args.binary)
        return
    if args.action == "events":
        for backend in ["cpu", "cuda"]:
            experiment(folder, batch, args.binary, backend, 4)
        return
    if args.action == "controls":
        events.controls(folder, frame, batch, 4)
        save(folder / "suite.json", batch)
    if args.action == "collect":
        report["frame"] = event_report(folder, frame, batch)
        report["cape_5ms"] = read(args.out / "refined" / "refinement.json")
    folder = args.out / "giant"
    model, data = tower.generate()
    full = tower.deck(data, records, "12011")
    pulse = copy.deepcopy(full)
    tower.peak_window(pulse)
    if args.action == "controls":
        tower.write(folder, model, full)
        save(folder / "peak.json", pulse)
        run(
            folder / "model.json",
            folder / "peak.json",
            "Newton",
            folder / "ops-peak",
            30,
            threads=1,
        )
    if args.action == "tower":
        for backend in ["cpu", "cuda"]:
            experiment(folder, tower_suite(pulse, backend), args.binary, backend, 1, "peak")
            experiment(folder, tower_suite(full, backend), args.binary, backend, 1)
    if args.action == "collect":
        report["modes"] = modal_report(args.out / "modes.json")
        report["peak"] = tower_report(folder, model, pulse, peak=True)
        report["giant"] = tower_report(folder, model, full)
        report["queue"] = read(folder / "queue.json")
        for name in ("frame", "peak", "giant"):
            for backend in ("cpu", "cuda"):
                require(
                    report[name][backend]["binary_sha256"] == report["binary_sha256"],
                    "different executable",
                )
        require(
            report["queue"]["model_sha256"] == report["giant"]["model_sha256"]
            and report["queue"]["binary_sha256"] == report["binary_sha256"],
            "different queued analysis",
        )
        save(args.out / "study.json", report)


if __name__ == "__main__":
    main()
