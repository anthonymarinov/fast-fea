"""Generate a PEER 2015/14-inspired 35-story tower with an explicit floor grillage."""

import argparse
import json
import math
from pathlib import Path

from cases import DOFS
from events import PAIRS, motions
from measure import require

FT = 0.3048
G = 9.80665
NX, NY = 6, 4
WIDTH, DEPTH = 185 * FT, 135 * FT
# 101 psf of slab, deck, partitions and mechanical, 25 psf live,
# plus a benchmark allowance of 40 psf for framing and cladding.
PRESSURE = 166 * 4.4482216152605 / FT**2
HEIGHTS = {1: 22, 3: 15, 4: 15, 32: 17}


def section(area, iy, iz, torsion, vertical=False):
    return {
        "kind": "beam",
        "e": 200e9,
        "g": 77e9,
        "area": area,
        "iy": iy,
        "iz": iz,
        "j": torsion,
        "y": [1, 0, 0] if vertical else [0, 0, 1],
    }


def joint(f, i, j):
    return f"j{f}-{i}-{j}"


def generate(stories=35, divisions=6, yield_knm=850):
    require(1 <= stories <= 35 and divisions in (1, 2, 3, 6), "unsupported tower grid")
    require(0 < yield_knm < math.inf, "invalid hinge strength")
    d = divisions
    nx, ny = NX * d, NY * d
    dx, dy = WIDTH / nx, DEPTH / ny
    nodes, members, ties, springs = [], [], [], []

    def master(f):
        return joint(f, nx // 2, ny // 2)

    gravity, cuts = {}, {}
    drifts = []
    z = 0.0
    for i in range(0, nx + 1, d):
        for j in range(0, ny + 1, d):
            nodes.append({"id": joint(0, i, j), "xyz": [dx * i, dy * j, z], "fixed": DOFS})
    for f in range(1, stories + 1):
        z += HEIGHTS.get(f, 13) * FT
        factor = [1.0, 0.8, 0.62, 0.46][(f - 1) // 9]
        column = section(0.16 * factor, 0.014 * factor, 0.014 * factor, 0.015 * factor, True)
        beam = section(0.056 * factor, 0.00021 * factor, 0.007 * factor, 0.00004 * factor)
        secondary = section(0.0075, 0.000011, 0.000092, 0.00000085)
        slaves, cut = [], []
        for i in range(nx + 1):
            for j in range(ny + 1):
                key = joint(f, i, j)
                xyz = [dx * i, dy * j, z]
                node = {"id": key, "xyz": xyz}
                if key == master(f):
                    mass = WIDTH * DEPTH * PRESSURE / G
                    node["mass"] = [mass, mass, 0, 0, 0, mass * (WIDTH**2 + DEPTH**2) / 12]
                else:
                    slaves.append(key)
                nodes.append(node)
                weight = (
                    dx * dy * PRESSURE * (0.5 if i in (0, nx) else 1) * (0.5 if j in (0, ny) else 1)
                )
                gravity[key] = [0, 0, -weight, 0, 0, 0]
                if i % d == 0 and j % d == 0:
                    cut.append("c-" + key)
                    members.append(
                        {
                            "id": cut[-1],
                            "nodes": [joint(f - 1, i, j), key],
                            "section": column,
                            "p_delta": True,
                        }
                    )
                for axis in (0, 1):
                    k, line = (i, j) if axis == 0 else (j, i)
                    if k == 0:
                        continue
                    a = joint(f, i - (axis == 0), j - (axis == 1))
                    name = ("x-" if axis == 0 else "y-") + key
                    primary = line % d == 0
                    prop = beam if primary else secondary
                    # Two selected bays in each exterior frame, both ends.
                    span = (k - 1) // d
                    exterior = line in (0, ny if axis == 0 else nx)
                    hinged = exterior and span in (0, (NX if axis == 0 else NY) - 1)
                    for end in (0, 1):
                        if not hinged or (k - 1) % d != end * (d - 1):
                            continue
                        # Free the bending rotation 10% inside the primary span.
                        # Keep both coincident hinge nodes off the diaphragm.
                        h = f"h-{name}-{end}"
                        point = xyz.copy()
                        step = dx if axis == 0 else dy
                        point[axis] = (span + 0.1 + 0.8 * end) * d * step
                        b, c = h + "a", h + "b"
                        nodes.extend([{"id": b, "xyz": point}, {"id": c, "xyz": point}])
                        rot = ("ry", "rx")[axis]
                        ties.append(
                            {
                                "kind": "equal",
                                "master": b,
                                "slave": c,
                                "dofs": [t for t in DOFS if t != rot],
                            }
                        )
                        springs.append(
                            {
                                "id": h,
                                "nodes": [b, c],
                                "axis": rot,
                                "k": 1.5e9 * factor,
                                "yield_moment": yield_knm * 1000.0 * factor,
                                "b": 0.03,
                            }
                        )
                        members.append({"id": "seg-" + h, "nodes": [a, b], "section": prop})
                        a = c
                    members.append({"id": name, "nodes": [a, key], "section": prop})
        ties.append({"kind": "diaphragm", "master": master(f), "slaves": slaves})
        cuts[f"story-{f}"] = cut
        drifts.extend([[master(f - 1), master(f)], [joint(f - 1, 0, 0), joint(f, 0, 0)]])
    model = {
        "version": 1,
        "units": "SI",
        "nodes": nodes,
        "members": members,
        "constraints": ties,
        "springs": springs,
    }
    wi, wj = math.tau / 4.697, math.tau / 0.358
    beta = 2 * 0.0171 / (wi + wj)
    data = {
        "gravity": gravity,
        "rayleigh": [wi * wj * beta, beta],
        "watch": [master(f) for f in range(1, stories + 1)] + [joint(stories, 0, 0)],
        "story_cuts": cuts,
        "drifts": drifts,
        "scale_xy": [1.0, 1.0],
        "linear_solver": "sparse",
        "newton": "initial_stress",
        "equilibrium_rtol": 1e-12,
    }
    return model, data


def deck(data, records, key, steps=None):
    samples = records[key]
    if steps is not None:
        require(0 < steps < len(samples), "invalid prefix")
        samples = samples[: steps + 1]
    data = dict(data, ground_xy_m_s2=samples, dt_s=PAIRS[key][-1])
    return {"version": 1, "cases": [{"id": "tower-" + key, "kind": "history", "input": data}]}


def peak_window(suite):
    """Separate analysis from rest, with the vector peak at dynamic step 25."""
    (case,) = suite["cases"]
    xy = case["input"]["ground_xy_m_s2"]
    peak = max(range(1, len(xy)), key=lambda i: sum(x * x for x in xy[i]))
    require(peak > 24 and peak + 24 <= len(xy), "incomplete peak window")
    case["input"]["ground_xy_m_s2"] = [[0.0, 0.0]] + xy[peak - 24 : peak + 24]
    case["id"] = "tower-peak"


def write(root, model, suite):
    root.mkdir(parents=True, exist_ok=False)
    for name, value in [("model", model), ("suite", suite)]:
        (root / (name + ".json")).write_text(json.dumps(value, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stories", type=int, default=35)
    parser.add_argument("--divisions", type=int, default=6)
    parser.add_argument("--event", choices=PAIRS, default="12011")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--peak", action="store_true")
    parser.add_argument("--yield-knm", type=float, default=850)
    args = parser.parse_args()
    model, data = generate(args.stories, args.divisions, args.yield_knm)
    suite = deck(data, motions(args.source), args.event, args.steps)
    if args.peak:
        peak_window(suite)
    write(args.out, model, suite)
