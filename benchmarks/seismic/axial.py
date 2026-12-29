"""Replay the frozen section-based column experiment and build an OpenSees fixture."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from statistics import median

from cyclic import PARAMETERS, response
from measure import HERE, ROOT, require

REVISION = "d08327961b0c12531f87ca828ce050a8b4893566"
BASE = f"https://raw.githubusercontent.com/RESSLab-Team/resslab-hub-data/{REVISION}/columns/"
CATALOG = "ecf6c933eefa14e68ab37de8adfdfdfcc1b61cb86b30beb5cfd8517c3ba8b4f0"
RECORDS = "a0daf9b8180b91a9a4cc927614551c48c84bf396fc964779c68c9ddf036dbebf"
RESULT = HERE / "results/axial.json"
LAWS = ("bilinear", "compressed", "deteriorating", "combined")


def plastic_moment(section):
    """Independently integrate stresses by bisecting the plastic neutral axis."""
    d, b, t, w, f, g, p = (
        section[key]
        for key in (
            "depth_m",
            "flange_width_m",
            "flange_thickness_m",
            "web_thickness_m",
            "flange_yield_pa",
            "web_yield_pa",
            "compression_n",
        )
    )
    h = d / 2 - t
    require(
        all(map(math.isfinite, (d, b, t, w, f, g, p)))
        and h > 0
        and 0 < w <= b
        and min(t, f, g) > 0,
        "invalid section",
    )
    blocks = ((-d / 2, -h, b * f), (-h, h, w * g), (h, d / 2, b * f))

    def resultants(y):
        force = moment = 0.0
        for lo, hi, stress in blocks:
            cut = min(hi, max(lo, y))
            force += stress * ((cut - lo) - (hi - cut))
            moment += stress * (hi**2 + lo**2 - 2 * cut**2) / 2
        return force, moment

    lo, hi = 0.0, d / 2
    require(0 <= p < resultants(hi)[0], "invalid compression")
    for _ in range(70):
        mid = (lo + hi) / 2
        if resultants(mid)[0] < p:
            lo = mid
        else:
            hi = mid
    return resultants((lo + hi) / 2)[1]


def stiffness(s):
    t, w, b, d = (
        s[k] for k in ("flange_thickness_m", "web_thickness_m", "flange_width_m", "depth_m")
    )
    h = d - 2 * t
    inertia = w * h**3 / 12 + 2 * (b * t**3 / 12 + b * t * ((d - t) / 2) ** 2)
    length = s["shear_span_m"]
    return 1 / (length / (3 * s["e_pa"] * inertia) + 1 / (s["g_pa"] * w * h * length))


def source(path, name, download):
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE + urllib.parse.quote(name), timeout=60) as stream:
            data = stream.read()
        path.write_bytes(data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(root, download):
    path = root / "steel_columns.csv"
    require(source(path, path.name, download) == CATALOG, "catalog changed")
    with path.open(encoding="utf-8-sig") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["axial_lp"] == "Constant"
            and r["axis_of_bending"] == "Strong"
            and r["experimental_program"] not in {"Elkady & Lignos", "Cravero, Elkady & Lignos"}
        ]
    missing = {f"Popov_Bertero_Chandramouli_C-{i}" for i in range(1, 5)}
    tests = []
    for row in sorted(rows, key=lambda r: r["id"]):
        if row["id"] in missing:
            continue
        path = root / "records" / (row["id"] + ".csv")
        digest = source(path, "moment_rotation_strong/" + path.name, download)
        tests.append((row, path, digest))
    check_sources([(row["id"], sha) for row, _, sha in tests])
    return tests


def check_sources(pairs):
    digest = hashlib.sha256("".join(i + h for i, h in pairs).encode()).hexdigest()
    require(digest == RECORDS and len(pairs) == 92, "experimental cohort or source changed")


def score(row, path, sha, binary):
    with path.open(encoding="utf-8-sig") as f:
        samples = csv.reader(f)
        require(next(samples) == ["Chord Rotation [rads]", "Moment [kN-mm]"], "unexpected units")
        x, y = zip(*(map(float, r) for r in samples), strict=True)
    rot = [v - x[0] for v in x]
    moment = [v - y[0] for v in y]
    require(
        all(map(math.isfinite, x)) and all(map(math.isfinite, y)) and max(map(abs, moment)) > 0,
        "invalid history",
    )
    s = {
        key: float(row[field]) * scale
        for key, field, scale in (
            ("depth_m", "d_c", 0.001),
            ("flange_width_m", "b_cf", 0.001),
            ("flange_thickness_m", "t_cf", 0.001),
            ("web_thickness_m", "t_cw", 0.001),
            ("flange_yield_pa", "f_ymf", 1e6),
            ("web_yield_pa", "f_ymw", 1e6),
            ("compression_n", "p", 1),
            ("e_pa", "e_mc", 1e6),
            ("g_pa", "g_mc", 1e6),
            ("shear_span_m", "l_sc", 0.001),
        )
    }
    run = subprocess.run(
        [binary],
        input=json.dumps(dict(s, rotations=rot)) + "\n",
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    out = json.loads(run.stdout)
    k = stiffness(s)
    pure = plastic_moment(dict(s, compression_n=0))
    loaded = plastic_moment(s)
    for key, v in (("pure", pure), ("loaded", loaded), ("k", k)):
        require(math.isclose(out[key], v, rel_tol=1e-12), "section calculation mismatch")
    peak = max(map(abs, moment))
    record = {
        "id": row["id"],
        "program": row["experimental_program"],
        "protocol": row["lateral_lp"].strip(),
        "sha256": sha,
        "samples": len(rot),
        "compression_n": s["compression_n"],
        "pure_nm": pure,
        "loaded_nm": loaded,
        "measured_nm": peak,
    }
    error = 0.0
    for i, (name, pred) in enumerate(zip(LAWS, out["predictions"], strict=True)):
        expected = response(rot, k, loaded if i % 2 else pure, 0.02, PARAMETERS if i >= 2 else None)
        for actual, (m, _, _) in zip(pred, expected, strict=True):
            diff = abs(actual - m)
            require(diff < 1e-4, f"independent replay disagrees for {row['id']}")
            error = max(error, diff)
        predicted = max(map(abs, pred))
        record[name] = {
            "peak_nm": predicted,
            "peak_bias": predicted / peak - 1,
            "relative_l2": math.dist(pred, moment) / math.hypot(*moment),
        }
    return dict(record, replay_max_abs_nm=error)


def summarize(records):
    result = {}
    for law in LAWS:
        result[law] = {
            "median_abs_peak_error": median(abs(r[law]["peak_bias"]) for r in records),
            "median_relative_l2": median(r[law]["relative_l2"] for r in records),
        }
    for a, b in zip(LAWS[::2], LAWS[1::2], strict=True):
        deltas = [abs(r[b]["peak_bias"]) - abs(r[a]["peak_bias"]) for r in records]
        result[b].update(
            improved=sum(d < 0 for d in deltas),
            worse=sum(d > 0 for d in deltas),
            tied=deltas.count(0),
        )
    return result


def verify(report):
    require(
        report["revision"] == REVISION and report["parameters"] == PARAMETERS, "protocol changed"
    )
    rows = report["records"]
    check_sources([(r["id"], r["sha256"]) for r in rows])
    require(
        sum(r["samples"] for r in rows) == 262176
        and len({r["program"] for r in rows}) == 6
        and sum(r["protocol"] == "Monotonic" for r in rows) == 43
        and sum(r["compression_n"] == 0 for r in rows) == 5,
        "cohort changed",
    )
    for r in rows:
        require(
            0 < r["loaded_nm"] <= r["pure_nm"] < math.inf
            and 0 <= r["compression_n"] < math.inf
            and 0 <= r["replay_max_abs_nm"] < 1e-4
            and r["samples"] >= 2
            and 0 < r["measured_nm"] < math.inf,
            "invalid section or replay",
        )
        for key in LAWS:
            law = r[key]
            require(
                0 < law["peak_nm"] < math.inf
                and 0 <= law["relative_l2"] < math.inf
                and math.isclose(
                    law["peak_bias"], law["peak_nm"] / r["measured_nm"] - 1, abs_tol=1e-14
                ),
                "inconsistent score",
            )
        if not r["compression_n"]:
            require(
                r["bilinear"] == r["compressed"] and r["deteriorating"] == r["combined"],
                "zero-load mismatch",
            )
    require(report["summary"] == summarize(rows), "summary changed")
    return report


def summary():
    report = verify(json.loads(RESULT.read_bytes()))
    stats = report["summary"]
    cyclic = summarize([r for r in report["records"] if r["protocol"] != "Monotonic"])
    key = "median_abs_peak_error"
    after = stats["compressed"]
    return (
        f"On [92 other column tests](benchmarks/seismic/AXIAL.md), using prescribed compression "
        f"cut median absolute peak-moment error from {stats['bilinear'][key]:.1%} to {after[key]:.1%} "
        f"without fitting moment data. **On the 49 cyclic tests alone it rose from "
        f"{cyclic['bilinear'][key]:.1%} to {cyclic['compressed'][key]:.1%}.** "
        "The improvement came mainly from monotonic tests. Compression remains optional."
    )


def frame():
    import reference

    model = json.loads((HERE / "s1-nonlinear.json").read_text())
    case = json.loads((HERE / "s1-nonlinear-suite.json").read_text())["cases"][0]
    capacities = {}
    for i, h in enumerate(model["springs"]):
        del h["yield_moment"]
        h["axial_interaction"] = {
            "depth_m": 0.3,
            "flange_width_m": 0.15,
            "flange_thickness_m": 0.01,
            "web_thickness_m": 0.007,
            "flange_yield_pa": 300e6,
            "web_yield_pa": 310e6,
            "compression_n": (300e3, 700e3)[i % 2],
        }
        capacities[h["id"]] = plastic_moment(h["axial_interaction"])
    data = {
        "opensees": reference.ops.version(),
        "model": model,
        "case": case,
        "capacities": capacities,
        "response": reference.evaluate(model, case),
    }
    (reference.TARGET / "axial-frame.json.gz").write_bytes(
        gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frame", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--binary", type=Path, default=ROOT / "target/release/examples/axial_replay")
    args = p.parse_args()
    if args.frame:
        frame()
    if args.data:
        rows = [score(*spec, args.binary) for spec in inputs(args.data, args.download)]
        report = verify(
            {
                "revision": REVISION,
                "parameters": PARAMETERS,
                "records": rows,
                "summary": summarize(rows),
            }
        )
        RESULT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not args.frame or args.data:
        report = verify(json.loads(RESULT.read_text()))
        print(report["summary"])
        for program in sorted({r["program"] for r in report["records"]}):
            sub = [r for r in report["records"] if r["program"] == program]
            print(program, len(sub), summarize(sub))
