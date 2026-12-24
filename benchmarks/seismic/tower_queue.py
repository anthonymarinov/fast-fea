"""Replay four tower pulses serially and under a restricted CUDA worker budget."""

import argparse
from pathlib import Path

import events
import tower
from measure import check, require
from memory import sample_process
from opensees_compare import read, save
from study import describe, target
from suite_profile import digest, read_cases, response_hash
from tower_audit import audit, validate


def suite(data, records):
    cases = []
    for key in ("12011", "12041", "12052", "12071"):
        deck = tower.deck(data, records, key)
        tower.peak_window(deck)
        (case,) = deck["cases"]
        case["id"] = "pulse-" + key
        cases.append(case)
    return {"version": 1, "cases": cases}


def run(root, records, binary, budget):
    model, data = tower.generate()
    require(read(root / "model.json") == model, "wrong tower")
    deck = suite(data, records)
    out = {"binary_sha256": digest(binary), "model_sha256": digest(root / "model.json")}
    hashes = {}
    for name, count in (("serial", 1), ("queued", 4)):
        if count > 1:
            deck["cases"].reverse()
        path = root / (name + ".json")
        folder = root / name
        save(path, deck)
        command = [
            binary,
            "--analysis",
            "structure",
            "--backend",
            "cuda",
            "--threads",
            str(count),
            "--cuda-memory-mib",
            str(budget),
            "--model",
            root / "model.json",
            "--suite",
            path,
            "--out",
            folder,
        ]
        samples = sample_process(command, name)
        manifest = read(folder / "manifest.json")
        plan = manifest["cuda_memory"]
        workers = plan["workers"]
        require(
            plan["requested_workers"] == count
            and plan["estimated_bytes"] <= budget * (1 << 20)
            and (workers == 1 if count == 1 else 1 < workers < count),
            "adjust budget to exercise queue",
        )
        report = {
            "memory": plan,
            "elapsed_s": manifest["elapsed_s"],
            "peak_mib": max(v for _, v in samples),
            "samples": len(samples),
            "suite_sha256": digest(path),
            "cases": [],
        }
        stream = read_cases(folder, deck["cases"], workers, "cuda", newton="initial_stress")
        for case, record in zip(deck["cases"], stream, strict=True):
            key = case["id"]
            history = record["history"]
            details = describe(history)
            data = case["input"]
            check(record, target(history), 49, data["dt_s"])
            validate(audit(model, data, history), details["peak_base_n"])
            digest_history = response_hash(record)
            if name == "serial":
                hashes[key] = digest_history
            else:
                require(
                    hashes[key] == digest_history, f"changed response under contention for {key}"
                )
            if key == "pulse-12011":
                require(
                    digest_history == response_hash(read(root / "peak-cuda" / "case-0000.json")),
                    "changed isolated pulse",
                )
            report["cases"].append(
                dict(
                    details,
                    id=key,
                    response_sha256=digest_history,
                    reused_gravity=record["gravity_reused"],
                    shared_hits=record["gpu"]["influence_cache_hits"],
                )
            )
        out[name] = report
        print(name, workers, report["elapsed_s"], report["peak_mib"], flush=True)
    save(root / "queue.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--budget", type=int, default=2620)
    args = parser.parse_args()
    run(args.folder, events.motions(args.source), args.binary, args.budget)
