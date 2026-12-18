"""Synthetic OpenSees CPU workload for profiling only. Units are N, m, kg, s."""

import argparse
import json
import math
import time

import openseespy.opensees as ops

STORIES, BAYS, BAY, HEIGHT = 5, 3, 6.0, 3.6
DT = 0.015


def run(divisions, steps, algorithm):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    edge = BAYS * divisions
    pitch = BAY / divisions

    def node(floor, i, j):
        return 1 + (floor * (edge + 1) + i) * (edge + 1) + j

    # Geometrically nonlinear columns with a hollow steel box section.
    E, Fy, G = 200e9, 345e6, 77e9
    ops.geomTransf("PDelta", 1, 1, 0, 0)
    ops.geomTransf("Linear", 2, 0, 0, 1)
    ops.uniaxialMaterial("Steel02", 1, Fy, E, 0.01, 18.0, 0.925, 0.15)
    ops.section("Fiber", 1, "-GJ", G * 0.001)
    for sign in (-1, 1):
        y0, y1 = sorted([sign * 0.18, sign * 0.20])
        ops.patch("rect", 1, 2, 12, y0, -0.20, y1, 0.20)
        ops.patch("rect", 1, 12, 2, -0.18, y0, 0.18, y1)
    ops.beamIntegration("Lobatto", 1, 1, 4)
    ops.section("ElasticMembranePlateSection", 2, 20e9, 0.2, 0.15, 0.0)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    tag = 0
    for k in range(STORIES + 1):
        for i in range(edge + 1):
            for j in range(edge + 1):
                column = i % divisions == j % divisions == 0
                if not k and not column:
                    continue
                n = node(k, i, j)
                ops.node(n, i * pitch, j * pitch, k * HEIGHT)
                if not k:
                    ops.fix(n, 1, 1, 1, 1, 1, 1)
                    continue
                m = 850 * pitch**2 * (0.5 if i in (0, edge) else 1) * (0.5 if j in (0, edge) else 1)
                ops.mass(n, m, m, m, 0, 0, 0)
                ops.load(n, 0, 0, -9.81 * m, 0, 0, 0)
                if column:
                    tag += 1
                    ops.element("dispBeamColumn", tag, node(k - 1, i, j), n, 1, 1)
                for di, dj in ((1, 0), (0, 1)):
                    if (di and i and j % divisions == 0) or (dj and j and i % divisions == 0):
                        tag += 1
                        ops.element(
                            "elasticBeamColumn",
                            tag,
                            node(k, i - di, j - dj),
                            n,
                            0.025,
                            E,
                            G,
                            0.0001,
                            0.0015,
                            0.0002,
                            2,
                        )
                if i and j:
                    tag += 1
                    ops.element(
                        "ShellMITC4",
                        tag,
                        node(k, i - 1, j - 1),
                        node(k, i, j - 1),
                        n,
                        node(k, i - 1, j),
                        2,
                    )

    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-9, 25)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    if ops.analyze(10):
        raise RuntimeError("gravity did not converge")
    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()
    ops.rayleigh(0.15, 0.0, 0.001, 0.0)
    for dof, freq, amp in ((1, 1.15, 6.0), (2, 1.7, 4.0)):
        acc = []
        for step in range(steps + 1):
            t = step * DT
            a = 2 * math.pi * freq * t
            acc.append(
                amp
                * math.sin(math.pi * min(t / 5, 1)) ** 2
                * (math.sin(a) + 0.3 * math.sin(3.1 * a))
            )
        ops.timeSeries("Path", dof + 1, "-dt", DT, "-values", *acc)
        ops.pattern("UniformExcitation", dof + 1, dof, "-accel", dof + 1)

    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-9, 25)
    ops.algorithm(algorithm)
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    iterations = 0
    peak = strain = 0.0
    start = time.perf_counter()
    for step in range(steps):
        if ops.analyze(1, DT):
            raise RuntimeError(f"failed at step {step + 1}")
        iterations += ops.testIter()
        peak = max(peak, abs(ops.nodeDisp(node(STORIES, 0, 0), 1)))
        _, eps = ops.eleResponse(1, "section", 1, "fiber", 0.195, 0.18, "stressStrain")
        strain = max(strain, abs(eps))
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
                "opensees": ops.version(),
                "algorithm": algorithm,
                "divisions": divisions,
                "equations": ops.systemSize(),
                "elements": tag,
                "shells": STORIES * edge**2,
                "steps": steps,
                "iterations": iterations,
                "peak_roof_x_m": peak,
                "peak_base_fiber_strain": strain,
                "nominal_yield_strain": Fy / E,
                "transient_wall_s": elapsed,
            }
        )
    )
    ops.wipe()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("divisions", type=int, choices=[1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--algorithm", choices=["Newton", "ModifiedNewton"], default="Newton")
    args = parser.parse_args()
    run(args.divisions, args.steps, args.algorithm)
