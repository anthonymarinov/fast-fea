"""Rebuild independent OpenSees reference responses from the public SI inputs."""

import json
import math
import time
from pathlib import Path

import openseespy.opensees as ops
from cases import DOFS, HERE, history_text

TARGET = Path(__file__).resolve().parents[2] / "tests/reference/seismic"


def build(model, *, system="UmfPack", numberer="RCM"):
    if any(h.get("deterioration") is not None for h in model.get("springs", [])):
        raise ValueError("OpenSees Steel01 cannot represent cyclic deterioration")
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
        ops.geomTransf("PDelta" if member.get("p_delta") else "Linear", i, *z)
        ops.element(
            "elasticBeamColumn", i, a, b, s["area"], s["e"], s["g"], s["j"], s["iy"], s["iz"], i
        )
    for tag, spring in enumerate(model.get("springs", []), len(model["members"]) + 1):
        a, b = [tags[n] for n in spring["nodes"]]
        strength = spring.get("yield_moment")
        if spring.get("axial_interaction") is not None:
            from axial import plastic_moment

            if strength is not None:
                raise ValueError("ambiguous hinge strength")
            strength = plastic_moment(spring["axial_interaction"])
        ops.uniaxialMaterial("Steel01", tag, strength, spring["k"], spring["b"])
        ops.element(
            "zeroLength",
            tag,
            a,
            b,
            "-mat",
            tag,
            "-dir",
            DOFS.index(spring["axis"]) + 1,
            "-doRayleigh",
            1,
        )
    for c in model.get("constraints", []):
        if c["kind"] == "equal":
            ops.equalDOF(
                tags[c["master"]], tags[c["slave"]], *[DOFS.index(d) + 1 for d in c["dofs"]]
            )
            continue
        assert c["kind"] == "diaphragm"
        ops.rigidDiaphragm(3, tags[c["master"]], *(tags[n] for n in c["slaves"]))
    ops.constraints("Transformation")
    ops.numberer(numberer)
    ops.system(system)
    return tags


def transient(
    model,
    tags,
    data,
    *,
    algorithm="Newton",
    max_iterations=30,
    timing=None,
    system="UmfPack",
    numberer="RCM",
):
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for n, f in data["gravity"].items():
        ops.load(tags[n], *f)
    ops.test("NormDispIncr", 1e-12, 30)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    if timing is not None:
        start = time.perf_counter()
    if ops.analyze(10):
        raise RuntimeError("gravity")
    if timing is not None:
        timing["gravity_analyze_s"] = time.perf_counter() - start
    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()
    dt = data["dt_s"]
    divisions = data.get("subdivisions", 1)
    record = [[a * s for a, s in zip(pair, data["scale_xy"])] for pair in data["ground_xy_m_s2"]]
    for d in range(2):
        ops.timeSeries("Path", 2 + d, "-dt", dt, "-values", *[v[d] for v in record], 0.0)
        ops.pattern("UniformExcitation", 2 + d, d + 1, "-accel", 2 + d)
    alpha, eta = data["rayleigh"]
    ops.rayleigh(alpha, 0.0, eta, 0.0)
    ops.constraints("Transformation")
    ops.numberer(numberer)
    ops.system(system)
    ops.test("NormDispIncr", 1e-12, max_iterations)
    ops.algorithm(algorithm)
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    joints = {n: {"u": [], "absolute_xy_m_s2": []} for n in data["watch"]}
    drifts = [[] for _ in data["drifts"]]
    members = {m["id"]: i for i, m in enumerate(model["members"], 1)}
    shears = {name: [] for name in data.get("story_cuts", {})}
    hinges = {s["id"]: [] for s in model.get("springs", [])}
    analyze_s = 0.0
    iterations = 0
    for i, ground in enumerate(record):
        if i:
            if timing is not None:
                start = time.perf_counter()
            if ops.analyze(divisions, dt / divisions):
                raise RuntimeError(f"step {i}")
            if timing is not None:
                analyze_s += time.perf_counter() - start
                if not math.isclose(ops.getTime(), i * dt, rel_tol=1e-10, abs_tol=1e-12):
                    raise RuntimeError(f"unexpected OpenSees time at step {i}")
                iterations += ops.testIter()
        for n, outputs in joints.items():
            outputs["u"].append(ops.nodeDisp(tags[n]))
            outputs["absolute_xy_m_s2"].append(
                [ops.nodeAccel(tags[n], d + 1) + ground[d] for d in range(2)]
            )
        for row, (a, b) in zip(drifts, data["drifts"]):
            h = ops.nodeCoord(tags[b], 3) - ops.nodeCoord(tags[a], 3)
            row.append([(ops.nodeDisp(tags[b], d) - ops.nodeDisp(tags[a], d)) / h for d in (1, 2)])
        for name, row in shears.items():
            cut = data["story_cuts"][name]
            row.append([-sum(ops.eleForce(members[m], d) for m in cut) for d in [1, 2]])
        for tag, spring in enumerate(model.get("springs", []), len(model["members"]) + 1):
            rotation = ops.eleResponse(tag, "deformation")[0]
            moment = ops.eleResponse(tag, "material", 1, "stress")[0]
            hinges[spring["id"]].append([rotation, moment])
    if timing is not None:
        timing.update(dynamic_analyze_s=analyze_s, steps=(len(record) - 1) * divisions)
        # testIter reports only the most recent internal step.
        if divisions == 1:
            timing["dynamic_iterations"] = iterations
    result = {"joints": joints, "drifts": drifts}
    if shears:
        result["story_shears"] = shears
    if hinges:
        result["springs"] = hinges
    return result


def evaluate(model, case):
    tags = build(model)
    if case["kind"] == "history":
        return transient(model, tags, case["input"])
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
                {
                    "period_s": math.tau / math.sqrt(value),
                    "effective_mass": [x * x / norm for x in participation],
                }
            )
        return {"modes": modes}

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
    result = {
        "displacements": {n: ops.nodeDisp(tag) for n, tag in tags.items()},
        "reactions": {n: ops.nodeReaction(tag) for n, tag in tags.items()},
    }
    if len(model["members"]) <= 3:
        result["local_actions"] = {
            m["id"]: ops.eleResponse(i, "localForce") for i, m in enumerate(model["members"], 1)
        }
    return result


if __name__ == "__main__":
    for name in ("b0", "b1", "s1", "d1", "s1-motion", "s1-nonlinear"):
        model_name = name.removesuffix("-motion")
        model = json.loads((HERE / f"{model_name}.json").read_text())
        suite = json.loads((HERE / f"{name}-suite.json").read_text())
        results = {c["id"]: evaluate(model, c) for c in suite["cases"]}
        data = {"opensees": ops.version(), "cases": results}
        text = (
            history_text(data)
            if "pulse" in results
            else json.dumps(data, indent=2, allow_nan=False)
        )
        (TARGET / f"{name}.json").write_text(text + "\n")
    ops.wipe()
