"""Check Ridgecrest histories on four Newmark grids with fixed input and reporting times."""

import argparse
import copy
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

from measure import HERE, ROOT, check, require
from scale import recorded


def independent(model, case, divisions, folder):
    path = folder / f"ref-{divisions}.json.gz"
    if path.exists():
        with gzip.open(path) as archive:
            ref = json.load(archive)
        require(ref["model"] == model and ref["case"] == case, "reference input mismatch")
        return ref
    from reference import evaluate, ops

    ref = {
        "model": model,
        "case": case,
        "opensees": ops.version(),
        "response": evaluate(model, case),
    }
    ops.wipe()
    with gzip.open(path, "xt") as archive:
        json.dump(ref, archive, allow_nan=False)
    return ref


def envelope(rows):
    return [max(abs(sample[d]) for row in rows for sample in row) for d in range(2)]


def run(args, suite, ref, divisions, backend):
    suite = copy.deepcopy(suite)
    data = suite["cases"][0]["input"]
    data["newton"] = args.newton
    data["linear_solver"] = args.cpu_solver if backend == "cpu" else "sparse"
    folder = args.out / f"{backend}-{divisions}"
    path = folder.with_suffix(".json")
    path.write_text(json.dumps(suite))
    subprocess.run(
        [
            args.binary,
            "--analysis",
            "structure",
            "--backend",
            backend,
            "--model",
            HERE / "ridgecrest.json",
            "--suite",
            path,
            "--out",
            folder,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    (status,) = manifest["cases"]
    require(
        manifest["backend"] == backend
        and not manifest["failed"]
        and status["status"] == "ok"
        and status["id"] == suite["cases"][0]["id"],
        "failed motion or wrong backend",
    )
    result = json.loads((folder / status["file"]).read_text())
    require(
        result["newton"] == args.newton
        and result["linear_solver"] == (args.cpu_solver if backend == "cpu" else "cuda_sparse"),
        "wrong solution strategy",
    )
    if backend == "cuda":
        require(
            "full_retry" not in result["gpu"] and result["gpu"]["reduced_solves"] > 0,
            "unexpected CUDA retry or no updates",
        )
    target = ref["response"]
    error = check(result, target, len(data["ground_xy_m_s2"]), data["dt_s"], divisions)
    h = result["history"]
    return {
        "backend": backend,
        "newton": result["newton"],
        "linear_solver": result["linear_solver"],
        "subdivisions": divisions,
        "step_s": data["dt_s"] / divisions,
        "accepted": result["steps"],
        "worst": error,
        "reference_sha256": hashlib.sha256(json.dumps(target, sort_keys=True).encode()).hexdigest(),
        "peak_abs_drift_xy": envelope([row["xy"] for row in h["drifts"]]),
        "peak_abs_base_shear_xy_n": envelope([h["story_shears"]["story-1"]["xy_n"]]),
        "peak_abs_roof_center_xy_m_s2": envelope([h["joints"]["511"]["absolute_xy_m_s2"]]),
        "hinge_dissipation_j": sum(s["dissipated_j"][-1] for s in h["springs"].values()),
        "hinges_yielded": sum(s["first_yield_s"] is not None for s in h["springs"].values()),
        "max_work_imbalance_j": max(abs(e["balance_j"]) for e in h["energy"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--references", type=Path, help="Cache of exact OpenSees inputs and outputs"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/fast-fea")
    parser.add_argument("--cuda", action="store_true", help="Check sparse CUDA in addition to CPU")
    parser.add_argument(
        "--cpu-solver", choices=("condensed", "elastic_condensed"), default="condensed"
    )
    parser.add_argument("--newton", choices=("modified", "initial_stress"), default="modified")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    folder = args.references or args.out
    folder.mkdir(parents=True, exist_ok=True)
    model, suite, original = recorded()
    report = {
        "opensees": original["opensees"],
        "motion": suite["cases"][0]["id"],
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "report_dt_s": suite["cases"][0]["input"]["dt_s"],
        "runs": [],
    }
    for divisions in [1, 2, 4, 8]:
        case = suite["cases"][0]
        ref = original
        if divisions > 1:
            case["input"]["subdivisions"] = divisions
            ref = independent(model, case, divisions, folder)
            require(ref["opensees"] == original["opensees"], "different OpenSees version")
        for backend in ["cpu", "cuda"] if args.cuda else ["cpu"]:
            report["runs"].append(run(args, suite, ref, divisions, backend))
    path = args.out / "results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
