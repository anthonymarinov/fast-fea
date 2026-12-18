"""Generate the public three-story elastic frame. No engineering calibration."""

import json
from pathlib import Path

HERE = Path(__file__).parent
DOFS = ["x", "y", "z", "rx", "ry", "rz"]


def write(name, data):
    # One line per entity keeps diffs readable as members and nodes change.
    rows = []
    for key, value in data.items():
        if isinstance(value, list):
            value_text = "[\n    " + ",\n    ".join(json.dumps(x) for x in value) + "\n  ]"
        else:
            value_text = json.dumps(value)
        rows.append(f"  {json.dumps(key)}: {value_text}")
    (HERE / f"{name}.json").write_text("{\n" + ",\n".join(rows) + "\n}\n")


def frame():
    nodes, members, constraints = [], [], []
    for floor in range(4):
        ids = []
        for i in range(3):
            for j in range(3):
                name = f"{floor}{i}{j}"
                node = dict(id=name, xyz=[6 * i, 6 * j, round(3.6 * floor, 2)])
                nodes.append(node)
                if floor == 0:
                    node["fixed"] = DOFS
                    continue
                mass = 12000 + i * 3000
                node["mass"] = [mass, mass, 0, 0, 0, 0]
                if (i, j) != (1, 1):
                    ids.append(name)
                col = dict(
                    kind="beam",
                    e=200e9,
                    g=77e9,
                    area=0.034,
                    iy=0.0005,
                    iz=0.00085,
                    j=0.0003,
                    y=[1, 0, 0],
                )
                beam = dict(
                    kind="beam",
                    e=200e9,
                    g=77e9,
                    area=0.02,
                    iy=0.00015,
                    iz=0.0006,
                    j=0.00005,
                    y=[0, 0, 1],
                )
                for other, section in [
                    (f"{floor - 1}{i}{j}", col),
                    (f"{floor}{i - 1}{j}" if i else None, beam),
                    (f"{floor}{i}{j - 1}" if j else None, beam),
                ]:
                    if other:
                        members.append(
                            dict(id=f"{other}-{name}", nodes=[other, name], section=section)
                        )
        if floor:
            constraints.append(dict(kind="diaphragm", master=f"{floor}11", slaves=ids))
    return dict(version=1, units="SI", nodes=nodes, members=members, constraints=constraints)


if __name__ == "__main__":
    write("s1", frame())
    write(
        "s1-suite",
        dict(
            version=1,
            cases=[
                dict(id="roof", kind="static", loads={"322": [20000, -15000, -100000, 0, 0, 0]}),
                dict(id="modes", kind="modal", count=9),
            ],
        ),
    )
