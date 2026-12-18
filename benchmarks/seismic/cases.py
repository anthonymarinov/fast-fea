"""Generate synthetic SI fixtures for elastic and nonlinear response histories."""

import json
import math
import re
from pathlib import Path

HERE = Path(__file__).parent
DOFS = ["x", "y", "z", "rx", "ry", "rz"]


def history_text(data):
    """Use one line per vector for editable records and diffable reference outputs."""
    text = json.dumps(data, indent=2, allow_nan=False)
    return re.sub(r"\[[^\[\]]+\]", lambda m: json.dumps(json.loads(m[0])), text)


def write(name, data):
    if "cases" in data and data["cases"][0]["kind"] == "history":
        (HERE / f"{name}.json").write_text(history_text(data) + "\n")
        return
    # One line per entity keeps diffs readable as members and nodes change.
    rows = []
    for key, value in data.items():
        if isinstance(value, list):
            value_text = "[\n    " + ",\n    ".join(json.dumps(x) for x in value) + "\n  ]"
        else:
            value_text = json.dumps(value)
        rows.append(f"  {json.dumps(key)}: {value_text}")
    (HERE / f"{name}.json").write_text("{\n" + ",\n".join(rows) + "\n}\n")


def frame(stories=3, bays=2):
    if stories < 1 or bays not in (2, 4, 6, 8):
        raise ValueError("Use positive story counts and 2, 4, 6 or 8 bays")
    middle = bays // 2
    nodes, members, constraints = [], [], []
    for floor in range(stories + 1):
        ids = []
        for i in range(bays + 1):
            for j in range(bays + 1):
                name = f"{floor}{i}{j}"
                node = {"id": name, "xyz": [6 * i, 6 * j, round(3.6 * floor, 2)]}
                nodes.append(node)
                if floor == 0:
                    node["fixed"] = DOFS
                    continue
                mass = 12000 + i * (6000 // bays)
                node["mass"] = [mass, mass, 0, 0, 0, 0]
                if (i, j) != (middle, middle):
                    ids.append(name)
                col = {
                    "kind": "beam",
                    "e": 200e9,
                    "g": 77e9,
                    "area": 0.034,
                    "iy": 0.0005,
                    "iz": 0.00085,
                    "j": 0.0003,
                    "y": [1, 0, 0],
                }
                beam = {
                    "kind": "beam",
                    "e": 200e9,
                    "g": 77e9,
                    "area": 0.02,
                    "iy": 0.00015,
                    "iz": 0.0006,
                    "j": 0.00005,
                    "y": [0, 0, 1],
                }
                for other, section in [
                    (f"{floor - 1}{i}{j}", col),
                    (f"{floor}{i - 1}{j}" if i else None, beam),
                    (f"{floor}{i}{j - 1}" if j else None, beam),
                ]:
                    if other:
                        members.append(
                            {"id": f"{other}-{name}", "nodes": [other, name], "section": section}
                        )
        if floor:
            constraints.append(
                {"kind": "diaphragm", "master": f"{floor}{middle}{middle}", "slaves": ids}
            )
    return {
        "version": 1,
        "units": "SI",
        "nodes": nodes,
        "members": members,
        "constraints": constraints,
    }


def nonlinear(stories=3, bays=2):
    model = frame(stories, bays)
    middle = str(bays // 2) * 2
    model["springs"] = []
    xyz = {node["id"]: node["xyz"] for node in model["nodes"]}
    for member in model["members"]:
        a, b = member["nodes"]
        if a[:-2] != b[:-2]:
            member["p_delta"] = True
            continue
        # Add flexibility at the ends framing into each floor's middle column.
        # Those column joints are retained nodes in both constraint handlers.
        for i, end in enumerate([a, b]):
            if end[-2:] != middle:
                continue
            axis = "ry" if xyz[a][0] != xyz[b][0] else "rx"
            duplicate = f"end-{member['id']}"
            model["nodes"].append({"id": duplicate, "xyz": xyz[end]})
            member["nodes"][i] = duplicate
            model["springs"].append(
                {
                    "id": f"h-{member['id']}",
                    "nodes": [end, duplicate],
                    "axis": axis,
                    "k": 2e8,
                    "yield_moment": 125000.0,
                    "b": 0.03,
                }
            )
            model["constraints"].append(
                {
                    "kind": "equal",
                    "master": end,
                    "slave": duplicate,
                    "dofs": [d for d in DOFS if d != axis],
                }
            )
    return model


def oscillator():
    section = {
        "kind": "beam",
        "e": 200e9,
        "g": 77e9,
        "area": 0.03,
        "iy": 0.00008,
        "iz": 0.00012,
        "j": 0.00005,
        "y": [1, 0, 0],
    }
    return {
        "version": 1,
        "units": "SI",
        "nodes": [
            {"id": "0", "xyz": [0, 0, 0], "fixed": DOFS},
            {"id": "1", "xyz": [0, 0, 3], "fixed": DOFS[1:], "mass": [20000, 0, 0, 0, 0, 0]},
            {"id": "2", "xyz": [0, 0, 6], "fixed": DOFS[1:], "mass": [16000, 0, 0, 0, 0, 0]},
        ],
        "members": [
            {"id": "a", "nodes": ["0", "1"], "section": section},
            {"id": "b", "nodes": ["1", "2"], "section": section},
        ],
    }


def motion(model, watch, drifts):
    dt = 0.02

    # A compact, reproducible synthetic pulse and 0.6 seconds of free vibration.
    def pulse(t, hz):
        if t >= 1.2:
            return 0.0
        return round(3 * math.sin(math.pi * t / 1.2) ** 2 * math.sin(math.tau * hz * t), 10)

    samples = [[pulse(i * dt, 1.75), pulse(i * dt, 2.25)] for i in range(91)]
    gravity = {
        node["id"]: [0, 0, -node["mass"][0] * 9.81, 0, 0, 0]
        for node in model["nodes"]
        if "mass" in node
    }
    data = {
        "dt_s": dt,
        "ground_xy_m_s2": samples,
        "gravity": gravity,
        "rayleigh": [0.25, 0.001],
        "scale_xy": [1.0, -0.8],
        "watch": watch,
        "drifts": drifts,
    }
    return {"version": 1, "cases": [{"id": "pulse", "kind": "history", "input": data}]}


if __name__ == "__main__":
    write("s1", frame())
    write(
        "s1-suite",
        {
            "version": 1,
            "cases": [
                {
                    "id": "roof",
                    "kind": "static",
                    "loads": {"322": [20000, -15000, -100000, 0, 0, 0]},
                },
                {"id": "modes", "kind": "modal", "count": 9},
            ],
        },
    )
    write("d1", oscillator())
    write("d1-suite", motion(oscillator(), ["1", "2"], [["0", "1"], ["1", "2"]]))
    write("s1-nonlinear", nonlinear())
    record = motion(
        frame(),
        ["311", "322"],
        [["011", "111"], ["111", "211"], ["211", "311"], ["222", "322"]],
    )
    record["cases"][0]["input"]["story_cuts"] = {
        f"story-{f}": [f"{f - 1}{i}{j}-{f}{i}{j}" for i in range(3) for j in range(3)]
        for f in range(1, 4)
    }
    write("s1-motion-suite", record)
    write("s1-nonlinear-suite", record)
