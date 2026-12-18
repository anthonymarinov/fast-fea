"""Generate a two-component recorded-motion regression and independent OpenSees data."""

import argparse
import copy
import gzip
import hashlib
import json
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

from cases import HERE, write
from measure import require
from scale import generate

SOURCE_SHA256 = "ca29380a432a15142814322eec1a0bf199b15016a0e98548bdfcbba4ed9c0079"
DT = 0.01


def input_record(source):
    """Use the common absolute time grid from the pinned CGS V1 file."""
    require(hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE_SHA256, "wrong CLC file")
    channels = []
    for block, orientation, n in zip(
        source.read_text().split("/&")[:2], ("90 Deg", "360 Deg"), (31932, 32080), strict=True
    ):
        header, body = block.split("Format: (8f9.6)")
        require(
            orientation in header
            and "7/06/19, 03:16: 8.0 UTC" in header
            and "100 pts/sec in units of g" in header,
            "channel metadata mismatch",
        )
        samples = body.split()
        require(len(samples) == n, "truncated CLC channel")
        # 225.00 through 245.00 s inclusive. Preserve sign and E,N order.
        channels.append([float(Decimal(v) * Decimal("9.80665")) for v in samples[22500:24501]])
    return [
        [0.0, 0.0],
        *[list(pair) for pair in zip(*channels, strict=True)],
        *([[0.0, 0.0]] * 200),
    ]


def build(source):
    model, suite = generate(5, 2)
    case = suite["cases"][0]
    case["id"] = "ridgecrest-clc"
    data = case["input"]
    # Off-center diaphragm masters, unequal bays, tall first story,
    # mass eccentricity and a heavier mechanical floor. Keep all beam
    # and column axes orthogonal for the independent OpenSees builder.
    for node in model["nodes"]:
        x, y, z = node["xyz"]
        floor = round(z / 3.6)
        node["xyz"] = [
            [0.0, 5.5, 13.0][x // 6],
            [0.0, 7.0, 12.0][y // 6],
            [0.0, 4.8, 8.4, 12.0, 15.6, 19.2][floor],
        ]
        if "mass" in node:
            mass = node["mass"][0] * (1.25 if y == 0 else 1.0) * (1.3 if floor == 4 else 1.0)
            node["mass"][:2] = [mass, mass]
            data["gravity"][node["id"]][2] = -mass * 9.80665
    data.update(
        dt_s=DT,
        ground_xy_m_s2=input_record(source),
        scale_xy=[1.0, 1.0],
        residual_window_s=[21.01, 22.01],
        equilibrium_rtol=1e-12,
        newton="modified",
    )
    write("ridgecrest", model)
    write("ridgecrest-suite", suite)


def half_step_events(model, case):
    """Observe midpoints directly in a separate 200 Hz OpenSees run."""
    from reference import evaluate, ops

    refined = copy.deepcopy(case)
    data = refined["input"]
    data["dt_s"] /= 2
    ground = data["ground_xy_m_s2"]
    dense = [ground[0]]
    for a, b in pairwise(ground):
        dense.append([(x + y) / 2 for x, y in zip(a, b, strict=True)])
        dense.append(b)
    data["ground_xy_m_s2"] = dense
    target = evaluate(model, refined)
    ops.wipe()
    drifts = []
    for values in target["drifts"]:
        axes = []
        for d in range(2):
            index = max(range(len(values)), key=lambda i: abs(values[i][d]))
            axes.append({"index": index, "value": values[index][d]})
        drifts.append(axes)
    springs = {}
    for spring in model["springs"]:
        name = spring["id"]
        k, b = spring["k"], spring["b"]
        plastic = [(r - m / k) / (1 - b) for r, m in target["springs"][name]]
        increments = [abs(y - x) for x, y in pairwise([0.0, *plastic])]
        springs[name] = {
            "first_yield_index": next((i for i, x in enumerate(increments) if x > 1e-12), None),
            "dissipated_j": (1 - b) * spring["yield_moment"] * sum(increments),
        }
    return {
        "opensees": ops.version(),
        "dt_s": data["dt_s"],
        "samples": len(dense),
        "drift_peaks": drifts,
        "springs": springs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Rebuild inputs from the pinned CICLC.v1")
    parser.add_argument(
        "--events", type=Path, help="Also generate half-step extrema and hinge events"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New gzip JSON with inputs and all OpenSees samples"
    )
    args = parser.parse_args()
    if args.source:
        build(args.source)
    from reference import evaluate, ops

    model = json.loads((HERE / "ridgecrest.json").read_text())
    case = json.loads((HERE / "ridgecrest-suite.json").read_text())["cases"][0]
    response = evaluate(model, case)
    ops.wipe()
    data = {"model": model, "case": case, "opensees": ops.version(), "response": response}
    with (
        args.out.open("xb") as file,
        gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as archive,
    ):
        archive.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())
    if args.events:
        events = half_step_events(model, case)
        with args.events.open("x") as file:
            file.write(json.dumps(events, indent=2, allow_nan=False) + "\n")
