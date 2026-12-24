"""Rotate two GPU builds and two Newton strategies against a common three-site control."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import stations
from measure import HERE, ROOT, require
from opensees_compare import read, save
from suite_profile import digest
from throughput import references, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, required=True, help="throughput.py --stations reference.json"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument("--baseline-binary", type=Path, required=True)
    args = parser.parse_args()
    args.stations = True
    args.cpu_solver = args.cuda_solver = "sparse"
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    model, suite = stations.generate()
    cases = suite["cases"]
    ref = references(args, model, cases)
    control = read(HERE / "results/rows-stations.json")
    expected = hashlib.sha256(json.dumps(ref["responses"], sort_keys=True).encode()).hexdigest()
    require(expected == control["reference_sha256"], "unexpected reference histories")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "model.json").write_text(json.dumps(model))
    require(digest(out / "model.json") == control["model_sha256"], "unexpected frame")
    builds = {"baseline": args.baseline_binary, "current": args.binary}
    hashes = {k: digest(v) for k, v in builds.items()}
    require(hashes["baseline"] != hashes["current"], "identical builds")
    report = {
        "model_sha256": control["model_sha256"],
        "reference_sha256": expected,
        "builds": hashes,
        "affinity": sorted(os.sched_getaffinity(0)),
        "runs": [],
    }
    methods = [
        ("baseline", "cuda", "modified"),
        ("current", "cpu", "initial_stress"),
        ("current", "cuda", "modified"),
        ("current", "cpu", "modified"),
        ("current", "cuda", "initial_stress"),
    ]
    for i in range(len(methods)):
        for build, backend, strategy in methods:
            for case in cases:
                case["input"].update(
                    newton=strategy, equilibrium_rtol=1e-12, linear_solver="sparse"
                )
            path = out / f"{backend}-suite.json"
            path.write_text(json.dumps(suite))
            if strategy == "modified":
                require(digest(path) == control["suite_sha256"], "different station suite")
            folder = out / f"{build}-{backend}-{strategy}-{i}"
            trial = run(
                args, builds[build], folder, backend, 3, cases, ref["responses"], newton=strategy
            )
            report["runs"].append(
                dict(trial, build=build, newton=strategy, suite_sha256=digest(path))
            )
            print(folder.name, trial["solver_wall_s"], flush=True)
        methods.append(methods.pop(0))
    require(hashes == {k: digest(v) for k, v in builds.items()}, "changed binary")
    save(out / "results.json", report)


if __name__ == "__main__":
    main()
