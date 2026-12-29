"""Render the archived, one-launch engineering study separately from the rolling benchmark."""

import math

import cyclic_tower
import hinge_benchmark
from events import ORIGINAL, PAIRS, SORTED
from measure import HERE, require
from opensees_compare import read
from tower import HEIGHTS
from tower_audit import validate

RESULT = HERE / "results/tower-pairs.json"
CHART = HERE / "results/tower-drift.svg"


def verify(data):
    require(data["archives"] == [ORIGINAL, SORTED], "wrong record archives")
    full, peak, batch = data["giant"], data["peak"], data["frame"]
    require(
        full["steps"] == 2999
        and peak["steps"] == 48
        and full["dt_s"] == peak["dt_s"] == 0.01
        and full["model_sha256"] == peak["model_sha256"] == peak["opensees"]["model_sha256"],
        "tower cases differ",
    )
    require(
        peak["opensees"]["threads"] == 1
        and peak["opensees"]["timing"]["steps"] == 48
        and peak["opensees"]["algorithm"] == "Newton"
        and batch["opensees"]["workers"] == 4,
        "wrong control setup",
    )
    for case in [full, peak, batch]:
        for backend in ["cpu", "cuda"]:
            b = case[backend]
            require(
                0 < b["wall_s"] < math.inf
                and b["binary_sha256"] == data["binary_sha256"]
                and b["model_sha256"] == case["model_sha256"],
                "wrong executable, model or time",
            )
            if case is batch:
                require(b["workers"] == 4 and b["equations"] == 312, "wrong frame")
                continue
            require(
                (b["workers"], b["equations"], b["members"], b["joints"])
                == (1, 101150, 64365, 33530),
                "wrong tower size",
            )
            validate(b["audit"], case["response"]["peak_base_n"])
            if case is peak or backend == "cuda":
                c = b["comparison"]
                require(
                    c["reference"] == ("OpenSees" if case is peak else "CPU")
                    and 0 <= c["normalized_error"] <= 1e-4,
                    "failed tower comparison",
                )
    for key, event, control in zip(
        PAIRS, batch["events"], batch["opensees"]["trials"], strict=True
    ):
        n, dt = PAIRS[key][-2:]
        require(
            event["id"] == control["id"] == "ff-" + key
            and event["steps"] == control["timing"]["steps"] == n * (2 if dt == 0.02 else 1)
            and event["dt_s"] == min(0.01, dt)
            and control["threads"] == 1
            and control["model_sha256"] == batch["model_sha256"],
            "wrong motion",
        )
        for backend in ["cpu", "cuda"]:
            require(
                0 <= event[backend]["normalized_error"] <= 1e-4
                and 0 <= event[backend]["max_balance_j"] <= 1e-5,
                "failed event comparison",
            )
    fine = data["cape_5ms"]
    require(
        fine["opensees"]["timing"]["steps"] == 7200
        and fine["cpu"]["model_sha256"] == fine["opensees"]["model_sha256"] == batch["model_sha256"]
        and fine["opensees"]["suite_sha256"] == fine["cpu"]["suite_sha256"]
        and fine["cpu"]["binary_sha256"] == data["binary_sha256"]
        and 0 <= fine["comparison"]["normalized_error"] <= 1e-4,
        "wrong Cape Mendocino refinement",
    )
    require(
        all(0 < r["opensees"]["wall_s"] < math.inf for r in [peak, batch]), "invalid control time"
    )
    require(
        data["modes"][-1]["divisions"] == 6 and len(data["modes"][-1]["period_s"]) == 24,
        "missing modal screen",
    )
    queue = data["queue"]
    require(
        queue["binary_sha256"] == data["binary_sha256"]
        and queue["model_sha256"] == full["model_sha256"],
        "different queued tower",
    )
    serial = queue["serial"]
    queued = queue["queued"]
    plan = queued["memory"]
    require(
        serial["memory"]["workers"] == 1
        and 1 < plan["workers"] < plan["requested_workers"] == 4
        and plan["estimated_bytes"] <= plan["budget_bytes"],
        "unconstrained replay",
    )
    a = {c["id"]: c["response_sha256"] for c in serial["cases"]}
    b = {c["id"]: c["response_sha256"] for c in queued["cases"]}
    require(len(a) == 4 and a == b and list(a) == list(reversed(b)), "changed queued response")
    profile = full["response"]["profile"]
    require(
        [r["story"] for r in profile] == list(range(1, 36))
        and all(
            len(r["drift_xy"]) == 2
            and all(0 <= x <= full["response"]["peak_drift"] for x in r["drift_xy"])
            for r in profile
        ),
        "invalid drift profile",
    )


def readme(data):
    verify(data)
    full, peak, batch = data["giant"], data["peak"], data["frame"]
    runs = read(cyclic_tower.RESULT)
    cyclic_tower.verify_pair(runs, data["binary_sha256"])
    coarse, fine = runs["final"], runs["fine"]
    drift_change = abs(fine["cpu"]["peak_drift"] / coarse["cpu"]["peak_drift"] - 1)
    response = full["response"]
    count = sum(row["steps"] for row in batch["events"])
    rows = []
    for label, c in [
        ("35 stories, full Northridge record", full),
        ("Same tower, 48 steps around peak acceleration", peak),
        (f"4 stories, 11 earthquakes ({count:,} steps)", batch),
    ]:
        control = f"{c['opensees']['wall_s']:.2f}" if "opensees" in c else "Not run"
        rows.append(
            f"| {label} | {control} | {c['cpu']['wall_s']:.2f} | {c['cuda']['wall_s']:.2f} |"
        )
    return [
        "#### A 35-story steel tower under recorded shaking",
        "",
        f"The [San Francisco tower study](benchmarks/seismic/TOWER.md) uses a research model with **101,150 independent equations**, 64,365 frame members and 560 nonlinear hinges. Both Fast-FEA backends finished all 2,999 Northridge steps without a cutback. Peak story drift was **{100 * response['peak_drift']:.2f}%** and {response['yielded']} of 560 hinges yielded.",
        "",
        hinge_benchmark.summary(data, runs),
        "",
        "| Workload | OpenSees CPU (s) | Fast-FEA CPU (s) | Hybrid CUDA (s) |",
        "|---|---:|---:|---:|",
        *rows,
        "",
        "Each entry covers one run through output on a Ryzen 7 3700X and GeForce RTX 5060 Ti (28 December 2026). The full tower runs overlapped on separate CPU cores. The 11-event batch used four workers or four single-threaded OpenSees processes. OpenSees times come from the original checked runs. Other jobs shared this workstation.",
        "",
        f"Hybrid CUDA was {full['cpu']['wall_s'] / full['cuda']['wall_s']:.2f}× faster than CPU on the full record. Independent checks cover floor motion, energy and hinge response. OpenSees verified a separate 0.48 s tower test starting from rest ({peak['response']['yielded']} hinges yielded) and all 11 complete records on the smaller frame. The tower approximates a published building. These runs do not validate its seismic safety.",
        "",
        f"The [same 200-step test with deterioration](benchmarks/seismic/PAIRS.md#other-checked-runs) was repeated once per backend with profiling off. It took **{coarse['cpu']['wall_s']:.2f} s on CPU** and **{coarse['cuda']['wall_s']:.2f} s on hybrid CUDA**. Halving the time step changed peak drift by {drift_change:.2%} relative to the coarse result. This checks numerical sensitivity with an experimental hinge law.",
        "",
        "![35-story frame and peak interstory drift by floor in both horizontal directions during Northridge](benchmarks/seismic/results/tower-drift.svg)",
        "",
        "[Model assumptions, source records and reproduction](benchmarks/seismic/TOWER.md) · [Measurements and validation errors](benchmarks/seismic/results/tower-pairs.json)",
        "",
    ]


def chart(response):
    profile = response["profile"]
    peak = max((100 * v, r["story"]) for r in profile for v in r["drift_xy"])
    top = math.ceil(peak[0] * 2.5) * 0.4
    floor = [0]
    for i in range(1, 36):
        floor.append(floor[-1] + HEIGHTS.get(i, 13))

    def y(f):
        return 441 - 344 * floor[f] / floor[-1]

    def x(d):
        return 321 + 495 * d / top

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="918" height="505" viewBox="0 0 918 505" role="img" aria-labelledby="title desc">',
        '<title id="title">Peak story drift at the center of each floor</title>',
        f'<desc id="desc">Northridge, two horizontal components. Highest center drift {peak[0]:.2f}% at story {peak[1]}. Elevation is schematic and undeformed.</desc>',
        '<rect width="918" height="505" rx="12" fill="#f7fafc"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif" font-size="15" fill="#152a43">',
        '<text x="30" y="36" font-weight="bold" font-size="20">Northridge · peak interstory drift</text>',
        '<text x="30" y="61" fill="#40576a">35-story steel frame · absolute component peaks at floor centers</text>',
        '<text x="302" y="79" text-anchor="end" font-size="13">Story</text>',
    ]
    draw = lines.append
    for i in range(5):
        xx = x(top * i / 4)
        draw(f'<path d="M{xx:.1f} 91V441" stroke="#cbd8e1"/>')
        draw(f'<text x="{xx:.1f}" y="468" text-anchor="middle">{top * i / 4:g}%</text>')
    for f in [1, 5, 10, 15, 20, 25, 30, 35]:
        yy = y(f)
        draw(f'<path d="M321 {yy:.1f}H816" stroke="#dce6ee"/>')
        draw(f'<text x="302" y="{yy + 5:.1f}" text-anchor="end">{f}</text>')
    draw('<g fill="none" stroke="#6a8495">')
    for f in range(36):
        draw(f'<path d="M37 {y(f):.1f}h152l50 -17"/>')
    for i in range(7):
        draw(f'<path d="M{37 + 152 * i / 6:.1f} 441V97l50 -17"/>')
    for i in range(1, 5):
        draw(f'<path d="M{37 + 12.5 * i:.1f} {97 - 4.25 * i:.1f}h152v344"/>')
    draw("</g>")
    f = peak[1]
    draw(f'<path d="M37 {y(f):.1f}h152l50 -17" fill="none" stroke="#20354a" stroke-width="3"/>')
    draw('<text x="139" y="468" text-anchor="middle" fill="#40576a">Primary framing</text>')
    for j, color in enumerate(["#006c78", "#ad4e14"]):
        dash = 'stroke-dasharray="6 4"' if j else ""
        path = " ".join(f"{x(r['drift_xy'][j] * 100):.2f},{y(r['story']):.2f}" for r in profile)
        key = 690 + 104 * j
        draw(
            f'<g stroke="{color}" stroke-width="2.8" stroke-linejoin="round" fill="none" {dash}><polyline points="{path}"/><path d="M{key} 32h35"/></g>'
        )
        draw(f'<text x="{key + 44}" y="37" font-weight="bold" fill="{color}">{"XY"[j]}</text>')
    draw(f'<circle cx="{x(peak[0]):.1f}" cy="{y(f):.1f}" r="4" fill="#152a43"/>')
    draw(
        f'<text x="{x(peak[0]) + 11:.1f}" y="{y(f) + 5:.1f}" font-weight="bold">{peak[0]:.2f}% · L{f}</text>'
    )
    return "\n".join([*lines, "</g></svg>", ""])
