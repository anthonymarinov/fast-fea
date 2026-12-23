"""Generate the README's fixed-workload CPU and CUDA trend without plotting dependencies."""

import math
import statistics
from datetime import date
from html import escape

from measure import HERE, require

HISTORY = HERE / "results/history.json"
CHART = HERE / "results/ridgecrest-history.svg"
CASE = "recorded-frame"


def sample(report):
    case = report["cases"][CASE]
    return {
        "date": report["date"],
        "label": report.get("label", report["binary_sha256"][:7]),
        "machine": report["machine"],
        "binary_sha256": report["binary_sha256"],
        "experiment_sha256": case["experiment_sha256"],
        "model_sha256": case["model_sha256"],
        "reference_sha256": case["reference_sha256"],
        "cpu_solver": "elastic_condensed",
        "cpu_s": case["current_cpu"]["process_s"],
        "cuda_s": case["current_cuda"]["process_s"],
    }


def update(history, report):
    """One point per successive build. Rerunning the current executable replaces its point."""
    new = sample(report)
    require(bool(history), "missing benchmark history")
    prior = history[-1]
    require(
        new["model_sha256"] == prior["model_sha256"]
        and new["reference_sha256"] == prior["reference_sha256"],
        "different Ridgecrest workload",
    )
    repeat = (new["binary_sha256"], new["machine"]) == (prior["binary_sha256"], prior["machine"])
    return [*(history[:-1] if repeat else history), new]


def render(history, report):
    current = sample(report)
    require(history and history[-1] == current, "history does not match current snapshot")
    # Keep other hosts in the archive, but never splice their timings into this series.
    series = [p for p in history if p["machine"] == current["machine"]]
    times = []
    days = []
    for point in series:
        require(
            point["model_sha256"] == current["model_sha256"]
            and point["reference_sha256"] == current["reference_sha256"],
            "different Ridgecrest workload",
        )
        days.append(date.fromisoformat(point["date"]))
        label = point["label"]
        require(
            label.isprintable() and label == label.strip() and 1 <= len(label) <= 12,
            "use a short build label",
        )
        cpu, cuda = point["cpu_s"], point["cuda_s"]
        require(
            len(cpu) == len(cuda) >= 3 and all(0 < t < math.inf for t in cpu + cuda),
            "invalid paired history timings",
        )
        times.append((statistics.median(cpu), statistics.median(cuda)))
    require(days == sorted(days), "out-of-order benchmark dates")
    # Give same-day builds equal space. Bound the number of labels on long histories.
    n = len(series)
    # Leave room for both endpoints when intermediate dates are omitted.
    gap = max(1, math.ceil((n - 1) / 6))
    labels = {0, *range(n - 1, gap - 1, -gap)}
    high = max(max(t) for t in times)
    tick = max(0.5, math.ceil(high / 3.5) / 2)
    top = math.ceil(high / tick) * tick

    def x(i):
        return 495 if n == 1 else round(94 + 798 * i / (n - 1), 2)

    def y(v):
        return round(345 - 238 * v / top, 2)

    ink, muted, blue, orange = "#152a43", "#485e73", "#006499", "#b54214"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="970" height="443" viewBox="0 0 970 443" role="img" aria-labelledby="title desc">',
        '<title id="title">12-story Ridgecrest frame. Median elapsed seconds per build</title>',
        '<desc id="desc">'
        + escape(
            ". ".join(
                f"{p['date']} {p['label']}, CPU {a:.3f} s, hybrid CUDA {b:.3f} s"
                for p, (a, b) in zip(series, times, strict=True)
            )
        )
        + "</desc>",
        '<rect width="970" height="443" rx="12" fill="#f7fafc"/>',
        f'<g font-family="DejaVu Sans,Arial,sans-serif" font-size="15" fill="{ink}">',
        '<text x="29" y="35" font-size="22" font-weight="bold">12-story frame · Ridgecrest</text>',
        f'<text x="30" y="62" fill="{muted}">Median seconds per run · 2,201 steps · Lower is faster</text>',
    ]

    def mark(cx, cy, color, cpu):
        if cpu:
            return f'<circle cx="{cx}" cy="{cy}" r="4.5" fill="{color}"/>'
        return f'<rect x="{cx - 4:g}" y="{cy - 4:g}" width="8" height="8" fill="{color}"/>'

    for cx, name, color, cpu in [(655, "CPU", blue, True), (766, "Hybrid CUDA", orange, False)]:
        parts.extend(
            [
                f'<path d="M{cx - 18} 34h36" stroke="{color}" stroke-width="3"/>',
                mark(cx, 34, color, cpu),
                f'<text x="{cx + 26}" y="40" font-weight="bold">{name}</text>',
            ]
        )
    for j in range(round(top / tick) + 1):
        v = j * tick
        parts.append(f'<path d="M66 {y(v)}H932" stroke="#d4e0e9"/>')
        parts.append(f'<text x="51" y="{y(v) + 5}" text-anchor="end" fill="{muted}">{v:g}</text>')
    for k, color in enumerate([blue, orange]):
        coords = " ".join(f"{x(i)},{y(t[k])}" for i, t in enumerate(times))
        parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3.5" stroke-linejoin="round"/>'
        )
        for i, t in enumerate(times):
            parts.append(mark(x(i), y(t[k]), color, k == 0))
            if i in labels:
                upper = t[k] > t[1 - k] or (k == 0 and t[0] == t[1])
                ty = round(y(t[k]) + (-17 if upper else 25), 2)
                parts.append(
                    f'<text x="{x(i)}" y="{ty}" fill="{color}" text-anchor="middle" font-weight="bold">{t[k]:.2f}</text>'
                )
    for i in sorted(labels):
        parts.append(
            f'<text x="{x(i)}" y="383" text-anchor="middle" font-weight="bold">{escape(series[i]["label"])}</text>'
        )
        parts.append(
            f'<text x="{x(i)}" y="407" text-anchor="middle" fill="{muted}" font-size="14">{days[i].isoformat()}</text>'
        )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"
