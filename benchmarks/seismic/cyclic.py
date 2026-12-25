"""Independent backstress replay and checks for both experimental programs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from measure import HERE, require

RESULT = HERE / "results/cyclic.json"
PARAMETERS = {"onset_rad": 0.0, "capacity_rad": 0.27, "residual_fraction": 0.28}
PROGRAMS = {
    "development": ["A3", "B3", "C3"],
    "transfer": ["C1", "C2", "C3", "C5", "C6", "C7", "C8", "C9", "C10"],
}
# SHA-256 of the ordered source hashes and prefix and scoring sample counts.
SPLIT = "e84add91cfb4f22df6174d5677d7c3a3580e757e3c75aa835bb2599b140c1ab3"


def response(rotations, k, strength, b, loss):
    """Use a series plastic strain and linear backstress, independently of Rust."""
    hard = k * b / (1 - b)
    plastic = z = dissipated = 0.0
    if loss:
        start, end = loss.get("onset_rad", 0.0), loss["capacity_rad"]
        slope = (1 - loss["residual_fraction"]) / (end - start)

        def scale(x):
            return 1 - slope * (min(max(x, start), end) - start)

    for theta in rotations:
        xi = k * (theta - plastic) - hard * plastic
        if abs(xi) > strength:
            dp = math.copysign((abs(xi) - strength) / (k + hard), xi)
            if loss:
                # On the plastic leg use external work minus the change
                # of stored energy. Simpson integrates the quadratic moment
                # exactly between knots, including during load reversals.
                step = abs(dp) / (1 - b)
                sign = math.copysign(1.0, dp)
                left = theta - sign * step
                m0 = k * (left - plastic)
                u0 = 0.5 * (m0**2 / k + hard * plastic**2)
                plastic += dp
                m1 = k * (theta - plastic)
                u1 = 0.5 * (m1**2 / k + hard * plastic**2)
                work = scale(z) * u0 - scale(z + step) * u1
                a = z
                for c in (start, end, z + step):
                    if a < c <= z + step:
                        ma = m0 + b * k * sign * (a - z)
                        mc = m0 + b * k * sign * (c - z)
                        work += (
                            sign
                            * (c - a)
                            / 6
                            * (scale(a) * ma + 2 * scale((a + c) / 2) * (ma + mc) + scale(c) * mc)
                        )
                        a = c
                z += step
                dissipated += work
            else:
                plastic += dp
                dissipated += strength * abs(dp)
        yield (scale(z) if loss else 1.0) * k * (theta - plastic), z, dissipated


def measurements(source):
    raw = [list(map(float, row.split())) for row in source.read_text().splitlines()[1:]]
    rot = [v[0] - raw[0][0] for v in raw]
    moment = [(v[1] - raw[0][1]) * 1000 for v in raw]
    elastic = next(i for i, x in enumerate(rot) if abs(x) >= 0.003)
    split = next(i for i, x in enumerate(rot, 1) if abs(x) >= 0.015)
    k = math.fsum(x * y for x, y in zip(rot[:elastic], moment[:elastic])) / math.fsum(
        x * x for x in rot[:elastic]
    )
    return rot, moment, split, k, max(map(abs, moment[:split]))


def check_trace(source, row):
    require(
        hashlib.sha256(source.read_bytes()).hexdigest() == row["sha256"],
        "changed source",
    )
    rot, mom, n, k, strength = measurements(source)

    def work(m):
        return math.fsum(
            (m[i] + m[i - 1]) * 0.5 * (rot[i] - rot[i - 1]) for i in range(n, len(rot))
        )

    errors = [0.0] * 3
    for name, loss in [("result", None), ("deteriorating", PARAMETERS)]:
        scores = row[name]
        trace = scores.pop("trace")
        predicted = []
        for actual, expected in zip(trace, response(rot, k, strength, 0.02, loss), strict=True):
            for j, (x, y) in enumerate(zip(actual, expected, strict=True)):
                require(math.isfinite(x - y), "nonfinite replay")
                errors[j] = max(errors[j], abs(x - y))
            predicted.append(expected[0])
        checks = {
            "prefix_samples": n,
            "scored_samples": len(rot) - n,
            "k_nm_per_rad": k,
            "yield_moment_nm": strength,
            "b": 0.02,
            "relative_l2": math.dist(mom[n:], predicted[n:]) / math.hypot(*mom[n:]),
            "predicted_peak_nm": max(map(abs, predicted[n:])),
            "measured_peak_nm": max(map(abs, mom[n:])),
            "predicted_work_j": work(predicted),
            "measured_work_j": work(mom),
        }
        if loss:
            checks.update(cumulative_plastic_rad=trace[-1][1], dissipated_j=trace[-1][2])
        require(scores.keys() == checks.keys(), "wrong metrics")
        for key, value in checks.items():
            require(math.isclose(scores[key], value, rel_tol=1e-10), f"inconsistent {key}")
    row["max_difference"] = dict(zip(("moment_nm", "cumulative_rad", "dissipated_j"), errors))


def verify(report):
    rows = report["records"]
    require(report["parameters"] == PARAMETERS, "changed frozen parameters")
    require(
        [(r["program"], r["specimen"]) for r in rows]
        == [(p, s) for p, tests in PROGRAMS.items() for s in tests],
        "wrong experimental split",
    )
    split = hashlib.sha256()
    for row in rows:
        a, b = row["result"], row["deteriorating"]
        split.update(f"{row['sha256']}{a['prefix_samples']}{a['scored_samples']}".encode())
        for key in [
            "prefix_samples",
            "scored_samples",
            "k_nm_per_rad",
            "yield_moment_nm",
            "b",
            "measured_peak_nm",
            "measured_work_j",
        ]:
            require(a[key] == b[key] and a[key] > 0, "different experiment or fit")
        require(
            a["b"] == 0.02 and b["cumulative_plastic_rad"] > 0 and b["dissipated_j"] > 0,
            "invalid law or path",
        )
        for result in (a, b):
            require(
                all(math.isfinite(v) for v in result.values())
                and result["relative_l2"] >= 0
                and result["predicted_peak_nm"] > 0,
                "invalid score",
            )
        for key, limit in [
            ("moment_nm", 1e-4),
            ("cumulative_rad", 1e-10),
            ("dissipated_j", 1e-4),
        ]:
            require(0 <= row["max_difference"][key] <= limit, f"replay mismatch in {key}")
    require(split.hexdigest() == SPLIT, "source or sample split changed")
    control = json.loads((HERE / "results/columns.json").read_bytes())
    require(
        [{k: r[k] for k in ("specimen", "sha256", "result")} for r in rows[:3]] == control,
        "changed development baseline",
    )


def fit(directory):
    """Reproduce the development-only experiments from the frozen protocol."""
    import numpy as np
    from scipy.optimize import least_squares

    data = []
    for ref in json.loads((HERE / "results/columns.json").read_bytes()):
        src = directory / (ref["specimen"] + ".txt")
        require(
            hashlib.sha256(src.read_bytes()).hexdigest() == ref["sha256"],
            "wrong development inputs",
        )
        rot, measured, n, k, strength = measurements(src)
        trials = np.asarray(list(response(rot, k, strength, 0.02, PARAMETERS)))
        z = trials[:, 1]
        moments = np.asarray([t[0] for t in response(rot, k, strength, 0.02, None)])
        data.append((np.asarray(measured[n:]), moments[n:], z[n:], strength / k))

    def run(normalized):
        def residual(params):
            onset, width, floor = params
            parts = []
            for ref, pred, z, y in data:
                x = z / (y if normalized else 0.01)
                g = 1 - (1 - floor) * np.clip((x - onset) / width, 0, 1)
                parts.append((g * pred - ref) / np.linalg.norm(ref))
            return np.concatenate(parts)

        result = least_squares(
            residual,
            [1.0, 25.0, 0.2],
            bounds=([0.0, 0.01, 0.01], [100.0, 500.0, 0.999]),
            x_scale="jac",
        )
        require(result.success, "fit failed")
        a, w, g = result.x
        unit = 1 if normalized else 0.01
        print(
            "yield multiples" if normalized else "radians",
            "onset",
            unit * a,
            "capacity",
            unit * (a + w),
            "residual",
            g,
            "RMS",
            math.sqrt(2 * result.cost / len(data)),
        )

    run(True)
    run(False)


def summarize(records):
    return {
        "history": median(r["relative_l2"] for r in records),
        "peak": median(abs(r["predicted_peak_nm"] / r["measured_peak_nm"] - 1) for r in records),
        "work": median(abs(r["predicted_work_j"] / r["measured_work_j"] - 1) for r in records),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.fit:
        fit(args.development)
    if args.traces:
        require(
            args.transfer and args.output,
            "supply --transfer and --output with --traces",
        )
        rows = []
        with args.traces.open() as traces:
            for line in traces:
                row = json.loads(line)
                folder = args.development if row["program"] == "development" else args.transfer
                check_trace(folder / (row["specimen"] + ".txt"), row)
                rows.append(row)
        result = {"parameters": PARAMETERS, "records": rows}
        verify(result)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    elif not args.fit:
        parser.error("provide --fit or --traces")
