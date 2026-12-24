"""Compare four concurrent Fast-FEA histories with four independent OpenSees processes."""

import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import cache
from pathlib import Path

from measure import HERE, ROOT, check, require
from opensees_compare import launch, read, record_trial, reference, save
from scale import generate, recorded_frame
from suite_profile import digest, read_cases, response_hash
from throughput import motions

CONTROLS = HERE / "results/parallel-controls.json"
REPEATS = HERE / "results/parallel-repeats.json"
VERIFIED = HERE / "results/parallel-verified.json"
WORKERS = 4
STORIES = (3, 6, 12, 24, 48)
RIDGE = "ridgecrest"
SIZES = {str(n): n for n in STORIES}


def inputs(key, solver="sparse"):
    if key == RIDGE:
        model, deck = recorded_frame(12, 6)
        case = deck["cases"][0]
        deck["cases"] = [dict(copy.deepcopy(case), id=f"clc-{i}") for i in range(WORKERS)]
    else:
        model, deck = generate(SIZES[key], 6)
        deck["cases"] = motions(deck["cases"][0])[:WORKERS]
    for case in deck["cases"]:
        case["input"].update(
            newton="modified", linear_solver=solver, equilibrium_rtol=1e-12, profile=False
        )
    return model, deck


def control(key, folder):
    model, deck = inputs(key)
    folder.mkdir(parents=True, exist_ok=False)
    model_path = folder / "model.json"
    model_path.write_text(json.dumps(model))
    jobs = []
    for i, case in enumerate(deck["cases"]):
        path = folder / f"case-{i}.json"
        save(path, {**deck, "cases": [case]})
        jobs.append((model_path, path, "Newton", folder / f"ops-{i}", 30))
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(launch, *args, threads=1) for args in jobs]
        elapsed = [f.result() for f in futures]
    wall = time.perf_counter() - start
    controls = []
    for args, t, case in zip(jobs, elapsed, deck["cases"], strict=True):
        _, path, name, out, _ = args
        record_trial(model_path, path, name, out, t)
        trial, _ = reference(out, model_path, path, case)
        controls.append({"id": case["id"], **trial})
    cores = sum(c["timing"]["history_cpu_s"] for c in controls) / wall
    data = {
        "key": key,
        "model_sha256": digest(model_path),
        "workers": WORKERS,
        "wall_s": wall,
        "cores": cores,
        "trials": controls,
    }
    save(folder / "control.json", data)
    print(key, wall, cores, flush=True)


def repeat_sizes(root):
    """Run two further groups per size. Reverse the sweep on the second pass."""
    extra = {key: [] for key in SIZES}
    for i, order in enumerate((reversed(SIZES), SIZES), start=2):
        for key in order:
            path = root / f"pass-{i}" / key
            control(key, path)
            extra[key].append(read(path / "control.json"))
    size_medians(read(root / CONTROLS.name), extra)
    save(root / REPEATS.name, extra)


def size_medians(controls, repeats):
    require(repeats.keys() == SIZES.keys(), "incomplete OpenSees sweep")
    medians = []
    for key in SIZES:
        additional = repeats[key]
        require(len(additional) == 2, "expected three process groups per size")
        first = controls[key]
        validate_control(key, first)
        require(
            len({fingerprint(group) for group in [first, *additional]}) == 3,
            "repeated OpenSees timing data",
        )
        for other in additional:
            validate_control(key, other)
            for a, b in zip(first["trials"], other["trials"], strict=True):
                require(
                    a["response_sha256"] == b["response_sha256"] and a["affinity"] == b["affinity"],
                    "different OpenSees sweep responses or affinity",
                )
        medians.append(statistics.median(x["wall_s"] for x in [first, *additional]))
    return medians


def equations(key):
    return 154 * (12 if key == RIDGE else SIZES[key])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_controls(root, key):
    folder = root / key
    data = read(folder / "control.json")
    model, deck = inputs(key)
    model_path = folder / "model.json"
    require(read(model_path) == model, "changed control model")
    targets = []
    for i, (case, saved) in enumerate(zip(deck["cases"], data["trials"], strict=True)):
        path = folder / f"case-{i}.json"
        require(read(path) == {**deck, "cases": [case]}, "changed control input")
        trial, target = reference(folder / f"ops-{i}", model_path, path, case)
        require({"id": case["id"], **trial} == saved, "changed control metadata")
        targets.append(target)
    validate_control(key, data)
    return data, targets


@cache
def input_hash(key, solver):
    return fingerprint(inputs(key, solver)[1])


@cache
def expected_control(key):
    model, deck = inputs(key)
    jobs = []
    for case in deck["cases"]:
        payload = json.dumps({**deck, "cases": [case]}, indent=2, allow_nan=False) + "\n"
        jobs.append(
            (
                case["id"],
                len(case["input"]["ground_xy_m_s2"]) - 1,
                hashlib.sha256(payload.encode()).hexdigest(),
            )
        )
    return hashlib.sha256(json.dumps(model).encode()).hexdigest(), jobs


def validate_control(key, data):
    model_hash, jobs = expected_control(key)
    trials = data["trials"]
    wall = data["wall_s"]
    require(
        data["key"] == key
        and len(trials) == data["workers"] == WORKERS
        and data["model_sha256"] == model_hash
        and 0 < wall < math.inf,
        "wrong control workload",
    )
    for t, (case_id, steps, expected) in zip(trials, jobs, strict=True):
        require(
            t["id"] == case_id
            and t["model_sha256"] == data["model_sha256"]
            and t["suite_sha256"] == expected
            and t["timing"]["steps"] == steps
            and t["opensees"] == "3.8.0"
            and t["algorithm"] == "Newton"
            and t["max_iterations"] == 30
            and t["system"] == "UmfPack"
            and t["numberer"] == "RCM"
            and t["threads"] == 1
            and t["affinity"] == trials[0]["affinity"]
            and len(set(t["affinity"])) == WORKERS
            and 0 < t["timing"]["history_cpu_s"]
            and 0 < t["timing"]["history_s"]
            and t["mean_cpu_cores"] == t["timing"]["history_cpu_s"] / t["timing"]["history_s"]
            and t["timing"]["history_s"] <= t["wall_s"] <= wall,
            "wrong control input or method",
        )
    cores = sum(t["timing"]["history_cpu_s"] for t in trials) / wall
    require(cores == data["cores"] and 1 < cores <= WORKERS * 1.01, "invalid process concurrency")
    if key == RIDGE:
        old = read(HERE / "results/pivots-recorded-frame.json")
        require(
            {t["response_sha256"] for t in trials} == {old["archive_response_sha256"]},
            "different Ridgecrest histories",
        )


def measure(key, binary, folder, cpu_solver, control, targets, previous):
    model, deck = inputs(key)
    folder.mkdir(parents=True, exist_ok=False)
    model_path = folder / "model.json"
    model_path.write_text(json.dumps(model))
    require(digest(model_path) == control["model_sha256"], "model mismatch")
    affinity = sorted(os.sched_getaffinity(0))
    require(affinity == control["trials"][0]["affinity"], "different CPU affinity")
    result = {
        "equations": equations(key),
        "workers": WORKERS,
        "affinity": affinity,
        "control_sha256": fingerprint(control),
        "cpu_solver": cpu_solver,
    }
    decks = {"cpu": inputs(key, cpu_solver)[1], "cuda": deck}
    for backend, request in decks.items():
        save(folder / f"{backend}.json", request)
        result[backend] = {"process_s": [], "input_sha256": fingerprint(request)}
    for repeat in range(3):
        for backend in ["cpu", "cuda"] if repeat % 2 == 0 else ["cuda", "cpu"]:
            out = folder / f"{backend}-{repeat}"
            command = [
                binary,
                "--analysis",
                "structure",
                "--backend",
                backend,
                "--threads",
                str(WORKERS),
                "--model",
                model_path,
                "--suite",
                folder / f"{backend}.json",
                "--out",
                out,
            ]
            start = time.perf_counter()
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            wall = time.perf_counter() - start
            record = result[backend]
            record["process_s"].append(wall)
            manifest = read(out / "manifest.json")
            require(manifest["equations"] == equations(key), "wrong equation count")
            cases = decks[backend]["cases"]
            responses = []
            for i, r in enumerate(read_cases(out, cases, WORKERS, backend)):
                require(r["profile"] is None and not r["cutbacks"], "profile or cutback")
                responses.append(response_hash(r))
                if targets and repeat == 0:
                    motion = cases[i]["input"]
                    err = check(r, targets[i], len(motion["ground_xy_m_s2"]), motion["dt_s"])
                    record["max_normalized_error"] = max(
                        record.get("max_normalized_error", 0), err["normalized_error"]
                    )
            require(
                record.setdefault("response_sha256", responses) == responses,
                "nondeterministic history",
            )
            if not targets:
                record["max_normalized_error"] = previous[backend]["max_normalized_error"]
                require(
                    responses == previous[backend]["response_sha256"],
                    "new OpenSees validation required",
                )
            print(key, backend, repeat, wall, flush=True)
    return result


def validate_case(key, case, control, cpu_solver):
    require(
        case["workers"] == WORKERS
        and case["equations"] == equations(key)
        and case["affinity"] == control["trials"][0]["affinity"]
        and case["control_sha256"] == fingerprint(control)
        and case["cpu_solver"] == cpu_solver,
        "changed parallel work or control",
    )
    for backend, solver in [("cpu", cpu_solver), ("cuda", "sparse")]:
        data = case[backend]
        times = data["process_s"]
        require(
            len(times) == 3
            and all(0 < t < math.inf for t in times)
            and data["input_sha256"] == input_hash(key, solver)
            and 0 <= data["max_normalized_error"] <= 1e-4
            and len(data["response_sha256"]) == WORKERS
            and all(len(h) == 64 for h in data["response_sha256"]),
            "invalid parallel trials",
        )
        if key == RIDGE:
            ref = read(HERE / "results/pivots-recorded-frame.json")
            method = "cuda_sparse" if backend == "cuda" else solver
            (target,) = [
                r["response_sha256"]
                for r in ref["fast_fea"]
                if r["solver"] == method and r["newton"] == "modified"
            ]
            require(data["response_sha256"] == [target] * WORKERS, "replicated histories diverged")


def verified(cases):
    # Freeze the numerical comparison separately from the variable launch times.
    return {
        key: {
            b: fingerprint(
                {field: value for field, value in row[b].items() if field != "process_s"}
            )
            for b in ("cpu", "cuda")
        }
        | {"control": row["control_sha256"]}
        for key, row in cases.items()
    }


def validate_report(report, controls):
    batch = report["parallel"]
    cases = batch["cases"]
    require(batch["binary_sha256"] == report["binary_sha256"], "mixed benchmark builds")
    require(set(cases) == set(controls) == {RIDGE, *SIZES}, "incomplete parallel snapshot")
    for key, case in cases.items():
        validate_control(key, controls[key])
        validate_case(key, case, controls[key], "elastic_condensed")
    require(verified(cases) == read(VERIFIED), "unverified parallel responses")
    for backend in ("cpu", "cuda"):
        expected = report["cases"]["recorded-frame"]["current_" + backend]["response_sha256"]
        require(
            cases[RIDGE][backend]["response_sha256"] == [expected] * WORKERS,
            "different single and parallel histories",
        )


def audit(folder):
    """Reopen every timed output before publishing a local run."""
    batch = read(folder / "results.json")
    for key, case in batch["cases"].items():
        root = folder / key
        model_hash, _ = expected_control(key)
        require(digest(root / "model.json") == model_hash, "changed parallel model")
        for backend in ("cpu", "cuda"):
            deck = read(root / f"{backend}.json")
            data = case[backend]
            require(fingerprint(deck) == data["input_sha256"], "changed parallel input")
            for i in range(len(data["process_s"])):
                path = root / f"{backend}-{i}"
                require(read(path / "manifest.json")["equations"] == equations(key), "wrong size")
                records = read_cases(path, deck["cases"], WORKERS, backend)
                hashes = []
                for record in records:
                    require(
                        record["profile"] is None and not record["cutbacks"], "profile or cutback"
                    )
                    hashes.append(response_hash(record))
                require(hashes == data["response_sha256"], "changed parallel results")
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--controls", type=Path, help="Generate fresh OpenSees runs into this directory"
    )
    parser.add_argument("--out", type=Path, help="Time Fast-FEA in a fresh directory")
    parser.add_argument("--reference", type=Path, help="Check against a local --controls directory")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument("--ridge-only", action="store_true", help="Replay one historic build")
    parser.add_argument(
        "--cpu-solver", default="elastic_condensed", choices=("condensed", "elastic_condensed")
    )
    args = parser.parse_args()
    require(len(os.sched_getaffinity(0)) == WORKERS, "use four cores")
    require(bool(args.controls) != bool(args.out), "choose --controls or --out")
    require(not args.reference or args.out, "--reference requires --out")
    keys = (RIDGE,) if args.ridge_only else (RIDGE, *SIZES)
    if args.controls:
        for key in keys:
            control(key, args.controls / key)
        save(
            args.controls / CONTROLS.name,
            {key: read(args.controls / key / "control.json") for key in keys},
        )
        if not args.ridge_only:
            repeat_sizes(args.controls)
        return
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"date": date.today().isoformat(), "binary_sha256": digest(args.binary), "cases": {}}
    if not args.reference:
        previous = read(HERE / "results/current.json")["parallel"]["cases"]
        archived = read(CONTROLS)
        require(verified(previous) == read(VERIFIED), "unverified prior responses")
    for key in keys:
        if args.reference:
            ref, targets = load_controls(args.reference, key)
            prior = None
        else:
            ref, targets = archived[key], None
            validate_control(key, ref)
            prior = previous[key]
            validate_case(key, prior, ref, args.cpu_solver)
        row = measure(key, args.binary, args.out / key, args.cpu_solver, ref, targets, prior)
        validate_case(key, row, ref, args.cpu_solver)
        report["cases"][key] = row
    require(report["binary_sha256"] == digest(args.binary), "executable changed during benchmark")
    save(args.out / "results.json", report)
    if args.reference:
        save(args.out / VERIFIED.name, verified(report["cases"]))


if __name__ == "__main__":
    main()
