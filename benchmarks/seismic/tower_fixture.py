"""Rebuild the small, redistributable OpenSees tower regression."""

import argparse
import gzip
import json
from pathlib import Path

from cases import motion
from tower import generate


def fixture():
    model, data = generate(stories=3, divisions=2)
    sample = motion(model, [], [])["cases"][0]["input"]
    xy = [[x * 2, y * 2] for x, y in sample["ground_xy_m_s2"]]
    data.update(dt_s=sample["dt_s"], ground_xy_m_s2=xy, profile=True)
    return model, {"id": "tower-test", "kind": "history", "input": data}


if __name__ == "__main__":
    from reference import build, ops, transient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model, case = fixture()
    ops.setNumThreads(1)
    try:
        result = transient(model, build(model), case["input"], max_iterations=30)
        report = {"opensees": ops.version(), "model": model, "case": case, "response": result}
        args.out.write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    finally:
        ops.wipe()
