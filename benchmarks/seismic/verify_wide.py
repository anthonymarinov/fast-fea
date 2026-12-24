"""Pin changed 48-story responses only after replay against the OpenSees archive."""

import argparse
from pathlib import Path

from measure import HERE, ROOT, check, require
from opensees_compare import read, save
from parallel import fingerprint
from scale import read_reference
from suite_profile import digest, read_cases, response_hash


def verify(folder):
    anchor = read(HERE / "results/pivots-suites.json")["wide"]["fair"]
    ref = read_reference(ROOT / "tests/reference/seismic/frame-48-8.json.gz")
    model = folder / "model.json"
    require(
        ref["opensees"] == "3.8.0"
        and ref["model"] == read(model)
        and digest(model) == anchor["model_sha256"]
        and fingerprint(ref["responses"]) == anchor["reference_sha256"],
        "different reference",
    )
    out = {
        k: anchor[k]
        for k in ("model_sha256", "reference_sha256", "suite_sha256", "cuda_suite_sha256")
    }
    for backend in ("cpu", "cuda"):
        path = folder / f"{backend}-suite.json"
        require(
            digest(path) == out["cuda_suite_sha256" if backend == "cuda" else "suite_sha256"],
            "different suite",
        )
        cases = read(path)["cases"]
        records = read_cases(folder / f"run-0-{backend}-4", cases, 4, backend)
        hashes = []
        errors = []
        for case, r in zip(cases, records, strict=True):
            motion = case["input"]
            errors.append(
                check(
                    r, ref["responses"][case["id"]], len(motion["ground_xy_m_s2"]), motion["dt_s"]
                )
            )
            hashes.append(response_hash(r))
        out[backend] = {"response_sha256": hashes, "errors": errors}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, verify(args.folder))
