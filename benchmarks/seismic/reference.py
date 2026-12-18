"""Rebuild independent OpenSees reference responses from the public SI inputs."""

import json
import math
from pathlib import Path

import openseespy.opensees as ops
from cases import DOFS, HERE

TARGET = Path(__file__).resolve().parents[2] / "tests/reference/seismic"


def build(model):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    tags = {}
    for i, node in enumerate(model["nodes"], 1):
        tags[node["id"]] = i
        ops.node(i, *node["xyz"])
        if "mass" in node:
            ops.mass(i, *node["mass"])
        if "fixed" in node:
            ops.fix(i, *(int(d in node["fixed"]) for d in DOFS))
    for i, member in enumerate(model["members"], 1):
        a, b = [tags[n] for n in member["nodes"]]
        s = member["section"]
        assert s["kind"] == "beam"
        # Here x and the y reference are orthogonal coordinate directions.
        # OpenSees expects a vector in the local x-z plane.
        x = [q - p for p, q in zip(ops.nodeCoord(a), ops.nodeCoord(b))]
        y = s["y"]
        z = [x[k - 2] * y[k - 1] - x[k - 1] * y[k - 2] for k in range(3)]
        ops.geomTransf("Linear", i, *z)
        ops.element(
            "elasticBeamColumn", i, a, b, s["area"], s["e"], s["g"], s["j"], s["iy"], s["iz"], i
        )
    for c in model.get("constraints", []):
        assert c["kind"] == "diaphragm"
        ops.rigidDiaphragm(3, tags[c["master"]], *(tags[n] for n in c["slaves"]))
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("UmfPack")
    return tags


def evaluate(model, case):
    tags = build(model)
    if case["kind"] == "modal":
        eigen = ops.eigen("-fullGenLapack", case["count"])
        modes = []
        for m, value in enumerate(eigen, 1):
            norm = 0.0
            participation = [0.0] * 3
            for node in model["nodes"]:
                if "mass" in node:
                    shape = ops.nodeEigenvector(tags[node["id"]], m)
                    for d, mass in enumerate(node["mass"]):
                        norm += mass * shape[d] ** 2
                        if d < 3:
                            participation[d] += mass * shape[d]
            modes.append(
                dict(
                    period_s=math.tau / math.sqrt(value),
                    effective_mass=[x * x / norm for x in participation],
                )
            )
        return dict(modes=modes)

    assert case["kind"] == "static"
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for node, force in case["loads"].items():
        ops.load(tags[node], *force)
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    if ops.analyze(1):
        raise RuntimeError(case["id"])
    ops.reactions()
    result = dict(
        displacements={n: ops.nodeDisp(tag) for n, tag in tags.items()},
        reactions={n: ops.nodeReaction(tag) for n, tag in tags.items()},
    )
    if len(model["members"]) <= 3:
        result["local_actions"] = {
            m["id"]: ops.eleResponse(i, "localForce") for i, m in enumerate(model["members"], 1)
        }
    return result


if __name__ == "__main__":
    for name in ("b0", "b1", "s1"):
        model = json.loads((HERE / f"{name}.json").read_text())
        suite = json.loads((HERE / f"{name}-suite.json").read_text())
        results = {c["id"]: evaluate(model, c) for c in suite["cases"]}
        data = dict(opensees=ops.version(), cases=results)
        (TARGET / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    ops.wipe()
