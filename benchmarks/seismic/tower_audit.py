"""Independent checks on exported SI histories of the regular tower."""

import math

from cyclic import response
from measure import require
from tower import DEPTH, FT, HEIGHTS, PRESSURE, WIDTH, G


def update(errors, key, diff):
    require(math.isfinite(diff), f"nonfinite {key}")
    errors[key] = max(errors.get(key, 0.0), abs(diff))


def check_hinges(model, history, errors):
    """Kinematic-hardening return map, with signed plastic rotation."""
    for h in model["springs"]:
        data = history["springs"][h["id"]]
        k, b, my = h["k"], h["b"], h["yield_moment"]
        loss = h.get("deterioration")
        rotations = data["rotation_rad"]
        path = response(rotations, k, my, b, loss)
        z = data["cumulative_plastic_rad"] if loss else [0.0] * len(rotations)
        first = None
        for t, m, w, a, (moment, cumulative, work) in zip(
            history["time_s"],
            data["moment_nm"],
            data["dissipated_j"],
            z,
            path,
            strict=True,
        ):
            if work > 0 and first is None:
                first = t
            update(errors, "moment_nm", m - moment)
            update(errors, "plastic_work_j", w - work)
            if loss:
                require(
                    math.isfinite(a) and abs(a - cumulative) <= 1e-11,
                    "plastic rotation",
                )
        require(data["first_yield_s"] == first, "first yield time")


def audit(model, data, h):
    floors = data["watch"][:-1]
    mass = WIDTH * DEPTH * PRESSURE / G
    polar = mass * (WIDTH**2 + DEPTH**2) / 12
    xy = data["ground_xy_m_s2"]
    dt = data["dt_s"]
    alpha, beta = data["rayleigh"]
    errors = {}
    kinetic = [0.0] * len(xy)
    forces = [[0.0, 0.0] for _ in xy]
    for f in range(len(floors), 0, -1):
        top = h["joints"][floors[f - 1]]
        below = h["joints"][floors[f - 2]] if f > 1 else None
        shear = h["story_shears"][f"story-{f}"]["xy_n"]
        drift = h["drifts"][2 * (f - 1)]["xy"]
        height = HEIGHTS.get(f, 13) * FT
        weight = (len(floors) - f + 1) * mass * G
        yaw_v = 0.0
        for i in range(1, len(xy)):
            yaw_v = 2 * (top["u"][i][5] - top["u"][i - 1][5]) / dt - yaw_v
            kinetic[i] += 0.5 * polar * yaw_v**2
        for j in (0, 1):
            v = acc = prior = rate = 0.0
            u = top["u"][0][j]
            for i, ground in enumerate(xy):
                a = top["absolute_xy_m_s2"][i][j]
                new_v = v + dt * 0.5 * (acc + a - ground[j])
                u += dt * 0.5 * (v + new_v)
                v, acc = new_v, a - ground[j]
                kinetic[i] += 0.5 * mass * v * v
                update(errors, "translation_m", top["u"][i][j] - u)
                base = below["u"][i][j] if below else 0.0
                slope = (top["u"][i][j] - base) / height
                update(errors, "drift", drift[i][j] - slope)
                # Recover initial elastic shear by removing the column
                # P-delta term. Its time derivative drives beta K0 damping.
                elastic = shear[i][j] + weight * slope
                if i:
                    rate = 2 * (elastic - prior) / dt - rate
                prior = elastic
                forces[i][j] += mass * (a + alpha * v)
                update(errors, "cut_balance_n", shear[i][j] + beta * rate + forces[i][j])
    for value, ledger in zip(kinetic, h["energy"], strict=True):
        update(errors, "kinetic_j", ledger["kinetic_j"] - value)
        update(errors, "balance_j", ledger["balance_j"])
    check_hinges(model, h, errors)
    return errors


def validate(errors, base):
    # This scalar shear reconstruction neglects the coupling of floor
    # twist with nonuniform column axial loads. It is a diagnostic with
    # a relative tolerance, separate from the signed solver comparison.
    limits = {
        "translation_m": 1e-10,
        "drift": 1e-12,
        "cut_balance_n": 1e-5 * base,
        "kinetic_j": 1e-5,
        "balance_j": 1e-5,
        "moment_nm": 1e-4,
        "plastic_work_j": 1e-5,
    }
    require(errors.keys() == limits.keys(), "incomplete audit")
    for key, limit in limits.items():
        require(
            0 <= errors[key] <= limit,
            f"tower {key} error {errors[key]} exceeds {limit}",
        )
