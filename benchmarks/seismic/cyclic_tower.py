"""Exercise deteriorating springs in a separate 200-step tower run."""

import argparse
import copy
import math
from pathlib import Path

import cyclic
import tower
from events import halve_step
from measure import HERE, check, require
from opensees_compare import read, save
from parallel import fingerprint
from residual_benchmark import segment
from study import describe, experiment, target, tower_suite, trial
from suite_profile import digest
from tower_audit import audit, validate

RESULT = HERE / "results/cyclic-tower.json"


def inputs(source):
    model, _ = tower.generate()
    require(model == read(source / "model.json"), "expected the regular 35-story tower")
    for spring in model["springs"]:
        spring["deterioration"] = cyclic.PARAMETERS
    deck = segment(read(source / "suite.json"))
    deck["cases"][0]["input"]["profile"] = False
    return model, deck


def refine(deck):
    result = copy.deepcopy(deck)
    data = result["cases"][0]["input"]
    data["dt_s"] /= 2
    data["ground_xy_m_s2"] = halve_step(data["ground_xy_m_s2"])
    return result


def collect(root, model, deck, binary, label):
    require(read(root / "model.json") == model, "changed cyclic springs or frame")
    data = deck["cases"][0]["input"]
    samples = len(data["ground_xy_m_s2"])
    result = {
        "parameters": cyclic.PARAMETERS,
        "steps": samples - 1,
        "dt_s": data["dt_s"],
        "binary_sha256": digest(binary),
    }
    for backend in ["cpu", "cuda"]:
        meta, records = trial(root, tower_suite(deck, backend), backend, 1, label)
        (record,) = records
        require(meta["binary_sha256"] == result["binary_sha256"], "different binaries")
        h = record["history"]
        if backend == "cpu":
            expected = target(h)
        comparison = check(record, expected, samples, data["dt_s"])
        errors = audit(model, data, h)
        summary = describe(h)
        validate(errors, summary["peak_base_n"])
        result[backend] = dict(
            **meta,
            **summary,
            audit=errors,
            yielded_sha256=fingerprint(
                sorted(k for k, r in h["springs"].items() if r["first_yield_s"] is not None)
            ),
            dissipated_j=math.fsum(r["dissipated_j"][-1] for r in h["springs"].values()),
            max_cumulative_rad=max(r["cumulative_plastic_rad"][-1] for r in h["springs"].values()),
            corrections=sum(s["corrections"] for s in record["accepted"]),
            factorizations=record["dynamic_factorizations"],
        )
        if backend == "cuda":
            result[backend].update(comparison=comparison, gpu=record["gpu"])
    verify(result)
    return result


def verify(result):
    cpu, cuda = result["cpu"], result["cuda"]
    require(
        (result["steps"], result["dt_s"]) in [(200, 0.01), (400, 0.005)]
        and result["parameters"] == cyclic.PARAMETERS
        and cpu["model_sha256"] == cuda["model_sha256"]
        and cpu["binary_sha256"] == cuda["binary_sha256"] == result["binary_sha256"]
        and 0 < cpu["yielded"] == cuda["yielded"] <= 560
        and cpu["yielded_sha256"] == cuda["yielded_sha256"]
        and all(
            math.isfinite(cpu[key])
            and cpu[key] > 0
            and math.isclose(cpu[key], cuda[key], rel_tol=1e-7)
            for key in ("dissipated_j", "max_cumulative_rad", "peak_drift", "peak_base_n")
        )
        and 0 <= cuda["comparison"]["normalized_error"] <= 1e-4
        and cuda["gpu"]["equilibrium_evaluations"] == cuda["corrections"] + result["steps"]
        and cuda["gpu"]["resident_loads"] > 0,
        "invalid cyclic tower comparison",
    )
    for meta in [cpu, cuda]:
        require(
            meta["equations"] == 101150
            and meta["workers"] == 1
            and 0 < meta["wall_s"] < float("inf")
            and meta["max_cumulative_rad"] > 0,
            "invalid tower workload",
        )
        validate(meta["audit"], meta["peak_base_n"])


def verify_pair(results, binary_sha256):
    coarse, fine = results["final"], results["fine"]
    for result in (coarse, fine):
        verify(result)
    require(
        coarse["steps"] == 200
        and fine["steps"] == 400
        and coarse["binary_sha256"] == fine["binary_sha256"] == binary_sha256
        and coarse["cpu"]["model_sha256"] == fine["cpu"]["model_sha256"]
        and all(coarse[k]["suite_sha256"] != fine[k]["suite_sha256"] for k in ("cpu", "cuda")),
        "wrong refinement pair",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="tower folder containing model.json and suite.json"
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--collect", action="store_true", help="check existing runs only")
    args = parser.parse_args()
    model, deck = inputs(args.source)
    if not args.collect:
        args.folder.mkdir()
        save(args.folder / "model.json", model)
    results = {}
    for label, suite in [("final", deck), ("fine", refine(deck))]:
        if not args.collect:
            for backend in ["cpu", "cuda"]:
                experiment(
                    args.folder,
                    tower_suite(suite, backend),
                    args.binary,
                    backend,
                    1,
                    label,
                )
        results[label] = collect(args.folder, model, suite, args.binary, label)
    verify_pair(results, digest(args.binary))
    save(args.folder / "cyclic-tower.json", results)
