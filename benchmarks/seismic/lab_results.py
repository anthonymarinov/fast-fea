"""Check physical comparison evidence without the experimental archives or SciPy."""

import hashlib
import json
import math
from statistics import median

import axial
import cyclic
from measure import HERE, require
from shake_table import ARCHIVE, CHANNELS, CONTROLS, TESTS, TRAIN, frame

LAB = HERE / "results/shake-table.json"
COLUMNS = HERE / "results/columns.json"


def verify(lab, columns):
    require(
        lab["archive_sha256"] == ARCHIVE
        and lab["training"] == TRAIN
        and lab["training_samples"] == 35783,
        "wrong calibration data",
    )
    p = lab["parameters"]
    require(
        len(p) == 5
        and all(0 < x < math.inf for x in p[:3])
        and all(0 <= x < math.inf for x in p[3:]),
        "invalid identification",
    )
    deck = (json.dumps(frame(p), indent=2, allow_nan=False) + "\n").encode()
    require(hashlib.sha256(deck).hexdigest() == lab["model_sha256"], "changed calibrated frame")
    for key, expected, count in (
        ("tests", list(enumerate(TESTS, 7)), 245886),
        ("controls", list(CONTROLS.items()), 269669),
    ):
        rows = lab[key]
        require(
            [(r["protocol"], r["file"]) for r in rows] == expected
            and sum(r["samples"] for r in rows) == count,
            "wrong test split or sample count",
        )
        for row in rows:
            errors = row["modal_max_errors"]
            require(
                len(errors) == 4
                and all(0 <= e < tol for e, tol in zip(errors, [1e-7, 1e-7, 1e-6, 1e-6])),
                "modal check failed",
            )
            require(set(row["scores"]) == set(CHANNELS), "missing instrument")
            for s in row["scores"].values():
                a, b = s["measured_peak"], s["predicted_peak"]
                require(
                    0 < a < math.inf
                    and 0 < b < math.inf
                    and math.isclose(s["peak_error_pct"], 100 * (b / a - 1), abs_tol=1e-10)
                    and -1 <= s["correlation"] <= 1
                    and 0 <= s["relative_l2"] < math.inf,
                    "invalid instrument comparison",
                )
    require([c["specimen"] for c in columns] == ["A3", "B3", "C3"], "wrong column tests")
    for c, n in zip(columns, [40986, 60114, 66565], strict=True):
        r = c["result"]
        require(
            r["prefix_samples"] + r["scored_samples"] == n
            and 0 < r["prefix_samples"] < n
            and r["b"] == 0.02
            and 0 <= r["relative_l2"] < math.inf
            and all(
                0 < r[k] < math.inf
                for k in (
                    "measured_peak_nm",
                    "predicted_peak_nm",
                    "k_nm_per_rad",
                    "yield_moment_nm",
                )
            )
            and all(math.isfinite(r[k]) for k in ("measured_work_j", "predicted_work_j")),
            "invalid column comparison",
        )


def readme():
    lab = json.loads(LAB.read_bytes())
    columns = json.loads(COLUMNS.read_bytes())
    verify(lab, columns)
    roof = [r["scores"]["roof_m_s2"] for r in lab["tests"]]
    error = median(abs(r["peak_error_pct"]) for r in roof)
    under = sum(r["peak_error_pct"] < 0 for r in roof)
    data = json.loads(cyclic.RESULT.read_bytes())
    cyclic.verify(data)
    held = [r for r in data["records"] if r["program"] == "transfer"]
    before, after = [cyclic.summarize([r[k] for r in held]) for k in ("result", "deteriorating")]
    improved = sum(r["deteriorating"]["relative_l2"] < r["result"]["relative_l2"] for r in held)
    return [
        "#### Comparison with measured steel-frame response",
        "",
        f"**The simple models miss important behavior.** After calibration on white noise, a two-story linear model underpredicted peak roof acceleration in {under} of 12 RWTH Aachen shake-table earthquake tests. Median absolute peak error was **{error:.1f}%**. An independent modal solution agreed with the computed acceleration to within 10⁻⁷ m/s².",
        "",
        f"The [optional deteriorating hinge](benchmarks/seismic/CYCLIC.md) improved signed moment histories on **{improved} of {len(held)} reserved steel-column tests**. Median relative L2 error fell from **{before['history']:.1%} to {after['history']:.1%}**, but median absolute peak error rose from **{before['peak']:.2%} to {after['peak']:.2%}**. The replay uses measured rotations and an early fit on each specimen. The three development columns supplied the deterioration parameters. Bilinear hinges remain the default.",
        "",
        axial.summary(),
        "",
        "[Experimental sources, errors and limits on use](benchmarks/seismic/SHAKE_TABLE.md) · [Shake-table scores](benchmarks/seismic/results/shake-table.json) · [Bilinear controls](benchmarks/seismic/results/columns.json) · [All 12 paired replays](benchmarks/seismic/results/cyclic.json)",
        "",
    ]


def independent_column_check(directory, columns):
    """Check the spring replay with a backstress return map and separate work integral."""
    for c in columns:
        source = directory / (c["specimen"] + ".txt")
        require(
            hashlib.sha256(source.read_bytes()).hexdigest() == c["sha256"], "column file changed"
        )
        raw = [list(map(float, s.split())) for s in source.read_text().splitlines()[1:]]
        rot = [x[0] - raw[0][0] for x in raw]
        mom = [(x[1] - raw[0][1]) * 1000 for x in raw]
        n = next(i for i, v in enumerate(rot, 1) if abs(v) >= 0.015)
        elastic = next(i for i, v in enumerate(rot) if abs(v) >= 0.003)
        r = c["result"]
        k = math.fsum(x * y for x, y in zip(rot[:elastic], mom[:elastic])) / math.fsum(
            x * x for x in rot[:elastic]
        )
        hardening = k * 0.02 / 0.98
        strength = max(map(abs, mom[:n]))
        plastic = 0.0
        computed = []
        for theta in rot:
            xi = k * (theta - plastic) - hardening * plastic
            plastic += math.copysign(max(abs(xi) - strength, 0) / (k + hardening), xi)
            computed.append(k * (theta - plastic))

        def work(x, rot=rot, n=n):
            return math.fsum(
                0.5 * (x[i - 1] + x[i]) * (rot[i] - rot[i - 1]) for i in range(n, len(x))
            )

        checks = {
            "prefix_samples": n,
            "scored_samples": len(rot) - n,
            "k_nm_per_rad": k,
            "yield_moment_nm": strength,
            "b": 0.02,
            "predicted_peak_nm": max(map(abs, computed[n:])),
            "measured_peak_nm": max(map(abs, mom[n:])),
            "predicted_work_j": work(computed),
            "measured_work_j": work(mom),
            "relative_l2": math.dist(mom[n:], computed[n:]) / math.hypot(*mom[n:]),
        }
        for key, value in checks.items():
            require(
                math.isclose(r[key], value, rel_tol=1e-10, abs_tol=1e-12),
                f"{c['specimen']} inconsistent {key}",
            )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Check measured column replays independently")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    replay = json.loads((args.directory / "results.json").read_bytes())
    verify(json.loads(LAB.read_bytes()), replay)
    require(
        [c["sha256"] for c in replay] == [c["sha256"] for c in json.loads(COLUMNS.read_bytes())],
        "wrong experimental sources",
    )
    independent_column_check(args.directory, replay)
