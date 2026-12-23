"""Prepare a flexible four-story steel frame and three recorded Ridgecrest inputs."""

import argparse
import copy
import gzip
import hashlib
import json
import zipfile
from decimal import Decimal
from pathlib import Path

from cases import DOFS, frame
from measure import HERE, require
from scale import recorded_frame

# USGS gmprocess 2.9.1 demo/ci38457511. These are additional sites of
# the same earthquake as the checked CI.CLC example, not independent events.
INPUT = HERE / "ridgecrest-stations.json.gz"
SOURCES = {
    "CCC": (
        "36f3e1828cc6753d74713b141a453ea361b4c31cfe813a248f18711ae4ac98e0",
        "03:19:37.0",
        (35430, 35402),
        3000,
    ),
    "TOW2": (
        "15fd29c135fd54a2c155c2ab17535bec53e550168931661d48fd853f6c005a1d",
        "03:19:31.0",
        (35562, 35540),
        2400,
    ),
}


def extract(station, raw):
    sha, clock, counts, start = SOURCES[station]
    require(hashlib.sha256(raw).hexdigest() == sha, "changed station file")
    channels = []
    for block, direction, count in zip(
        raw.decode().split("/&")[:2], ("90 Deg", "360 Deg"), counts, strict=True
    ):
        header, body = block.split("Format: (8f9.6)")
        require(
            f"38457511.CI.{station}." in header
            and f"7/06/19, {clock} UTC" in header
            and direction in header
            and "100 pts/sec in units of g" in header,
            "unexpected station, orientation or time grid",
        )
        values = body.split()
        require(len(values) == count, "truncated station file")
        channels.append(
            [float(Decimal(x) * Decimal("9.80665")) for x in values[start : start + 2001]]
        )
    return [
        [0.0, 0.0],
        *[list(pair) for pair in zip(*channels, strict=True)],
        *([[0.0, 0.0]] * 200),
    ]


def generate():
    model = frame(4, 2)
    # Let the actual beams transfer floor loads. No rigid diaphragms or
    # chained constraints. Each duplicated beam end owns one rotation.
    model["constraints"] = []
    model["springs"] = []
    xyz = {n["id"]: n["xyz"] for n in model["nodes"]}
    for m in model["members"]:
        a, b = m["nodes"]
        if xyz[a][2] != xyz[b][2]:
            m["p_delta"] = True
            continue
        axis = "ry" if xyz[a][0] != xyz[b][0] else "rx"
        for i, end in enumerate((a, b)):
            name = f"{m['id']}-{i}"
            duplicate = "end-" + name
            model["nodes"].append({"id": duplicate, "xyz": xyz[end]})
            model["constraints"].append(
                {
                    "kind": "equal",
                    "master": end,
                    "slave": duplicate,
                    "dofs": [d for d in DOFS if d != axis],
                }
            )
            m["nodes"][i] = duplicate
            model["springs"].append(
                {
                    "id": "h-" + name,
                    "nodes": [end, duplicate],
                    "axis": axis,
                    "k": 2e8,
                    "yield_moment": 75000.0,
                    "b": 0.03,
                }
            )
    _, suite = recorded_frame(4, 2)
    first = suite["cases"][0]
    first["id"] = "clc"
    readings = json.loads(gzip.decompress(INPUT.read_bytes()))
    for station in SOURCES:
        case = copy.deepcopy(first)
        case["id"] = station.lower()
        case["input"]["ground_xy_m_s2"] = readings[station]
        suite["cases"].append(case)
    return model, suite


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="Original gmprocess 2.9.1 wheel")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with zipfile.ZipFile(args.wheel) as archive:
        channels = {
            key: extract(key, archive.read(f"gmprocess/data/demo/ci38457511/raw/CI{key}.RAW"))
            for key in SOURCES
        }
    args.out.write_bytes(gzip.compress(json.dumps(channels, allow_nan=False).encode(), mtime=0))
