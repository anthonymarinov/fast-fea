"""Draw the README history and problem-size graphs from checked trials."""

import math
import statistics
from datetime import date
from html import escape

import parallel
from measure import HERE, require
from opensees_compare import read

HISTORY = HERE / "results/history.json"
CHART = HERE / "results/ridgecrest-history.svg"
CASE = "recorded-frame"
PARALLEL = HERE / "results/parallel-history.svg"
SCALE = HERE / "results/frame-scaling.svg"
CONTROL_HOST = "a Ryzen 7 3700X and GeForce RTX 5060 Ti"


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
        "parallel": report["parallel"]["cases"][parallel.RIDGE],
        "replayed": report["parallel"]["date"],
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


def series_for(history, report):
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
    return series, times


def render(history, report):
    series, times = series_for(history, report)
    reference = read(HERE / "results/pivots-recorded-frame.json")
    (run,) = reference["opensees"]
    require(
        reference["model_sha256"] == series[-1]["model_sha256"]
        and run["response_sha256"] == series[-1]["reference_sha256"]
        and run["timing"]["steps"] == 2201
        and run["threads"] == 8,
        "wrong single-history control",
    )
    return plot(
        "Ridgecrest · one history",
        "12 stories · 2,201 steps",
        [(p["label"], p["date"]) for p in series],
        times,
        [run["wall_s"]] if report["machine"] == CONTROL_HOST else [],
        f"8 threads requested · {run['mean_cpu_cores']:.2f} cores used on average",
    )


def medians(case):
    return tuple(statistics.median(case[b]["process_s"]) for b in ("cpu", "cuda"))


def parallel_charts(history, report):
    series, _ = series_for(history, report)
    controls = read(parallel.CONTROLS)
    parallel.validate_report(report, controls)
    visible = report["machine"] == CONTROL_HOST
    ref = controls[parallel.RIDGE]
    for p in series:
        parallel.validate_case(parallel.RIDGE, p["parallel"], ref, p["cpu_solver"])
        require(
            date.fromisoformat(p["replayed"]) >= date.fromisoformat(p["date"]),
            "replay precedes build",
        )
    history_chart = plot(
        "Ridgecrest · four histories",
        "12 stories · 2,201 steps per copy",
        [(p["label"], p["date"]) for p in series],
        [medians(p["parallel"]) for p in series],
        [ref["wall_s"]] if visible else [],
        f"4 processes · {ref['cores']:.2f} busy cores",
    )
    sizes = report["parallel"]["cases"]
    os_times = parallel.size_medians(controls, read(parallel.REPEATS))
    size_chart = plot(
        "Frame size · four motions",
        "Four 90-step pulses · six bays per direction",
        [(f"{sizes[k]['equations']:,} eq.", f"{k} stories") for k in parallel.SIZES],
        [medians(sizes[k]) for k in parallel.SIZES],
        os_times if visible else [],
        "4 processes",
    )
    return {PARALLEL: history_chart, SCALE: size_chart}


def plot(title, scope, ticks, times, control, note):
    n = len(times)
    gap = max(1, math.ceil((n - 1) / 6))
    labels = {0, *range(n - 1, gap - 1, -gap)}
    fixed = len(control) == 1
    values = [v for pair in times for v in pair] + control
    low, high = math.log10(min(values)), math.log10(max(values))
    span = max(high - low, 0.25)
    low -= 0.18 * span
    high += 0.12 * span

    def x(i):
        return 495 if n == 1 else round(100 + 790 * i / (n - 1), 2)

    def y(v):
        return round(361 - 260 * (math.log10(v) - low) / (high - low), 2)

    ink, muted, blue, orange, green = "#152a43", "#455c72", "#006499", "#b54214", "#087357"
    names = ["CPU", "Hybrid CUDA", "OpenSees CPU"]
    colors = [blue, orange, green]
    description = []
    for i, ((label, day), (a, b)) in enumerate(zip(ticks, times, strict=True)):
        text = f"{label} ({day}), CPU {a:.3f} s, hybrid CUDA {b:.3f} s"
        if control and not fixed:
            text += f", OpenSees CPU {control[i]:.3f} s"
        description.append(text)
    if fixed:
        description.append(f"Fixed OpenSees CPU control {control[0]:.3f} s, {note}")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="970" height="454" viewBox="0 0 970 454" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}. Elapsed seconds on a logarithmic scale.</title>',
        '<desc id="desc">' + escape(". ".join(description)) + "</desc>",
        '<rect width="970" height="454" rx="12" fill="#f7fafc"/>',
        f'<g font-family="DejaVu Sans,Arial,sans-serif" font-size="15" fill="{ink}">',
        f'<text x="29" y="34" font-size="22" font-weight="bold">{title}</text>',
        f'<text x="30" y="63" fill="{muted}">{scope} · Elapsed seconds (log scale) · Lower is faster</text>',
    ]

    def mark(cx, cy, k):
        c = colors[k]
        if k == 0:
            return f'<circle cx="{cx}" cy="{cy}" r="4.5" fill="{c}"/>'
        if k == 1:
            return f'<rect x="{cx - 4:g}" y="{cy - 4:g}" width="8" height="8" fill="{c}"/>'
        return f'<path d="M{cx} {cy - 6:g}l6 6 -6 6 -6 -6Z" fill="{c}"/>'

    for k, cx in enumerate([491, 595, 778][: 3 if control else 2]):
        dash = ' stroke-dasharray="7 5"' if k == 2 and fixed else ""
        parts.append(f'<path d="M{cx - 16} 29h32" stroke="{colors[k]}" stroke-width="3"{dash}/>')
        if not dash:
            parts.append(mark(cx, 29, k))
        parts.append(f'<text x="{cx + 24}" y="35" font-weight="bold">{names[k]}</text>')
    for exponent in range(math.floor(low), math.ceil(high) + 1):
        for multiplier in [1, 2, 3, 5, 7] if span < 1.5 else [1, 3]:
            v = multiplier * 10**exponent
            if 98 <= y(v) <= 362:
                parts.append(f'<path d="M69 {y(v)}H930" stroke="#d4e0e9"/>')
                parts.append(
                    f'<text x="55" y="{y(v) + 5:g}" text-anchor="end" fill="{muted}">{v:g}</text>'
                )
    if fixed:
        v = control[0]
        parts.append(
            f'<path d="M69 {y(v)}H930" stroke="{green}" stroke-width="3" stroke-dasharray="9 6"/>'
        )
        parts.append(
            f'<text x="100" y="{y(v) - 12:g}" fill="{green}" font-weight="bold">OpenSees · {v:.2f} s · {note} · fixed reference</text>'
        )
    series = [[t[k] for t in times] for k in (0, 1)]
    if control and not fixed:
        series.append(control)
    for k, samples in enumerate(series):
        coords = " ".join(f"{x(i)},{y(t)}" for i, t in enumerate(samples))
        parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{colors[k]}" stroke-width="3.5" stroke-linejoin="round"/>'
        )
    for k, samples in enumerate(series):
        for i, t in enumerate(samples):
            parts.append(mark(x(i), y(t), k))
            if i in labels:
                above = (
                    k == 2
                    or (k == 0 and times[i][0] >= times[i][1])
                    or (k == 1 and times[i][1] > times[i][0])
                )
                ty = y(t) + (-15 if above else 26)
                parts.append(
                    f'<text x="{x(i)}" y="{ty:g}" fill="{colors[k]}" text-anchor="middle" font-weight="bold">{t:.3f}</text>'
                )
    for i in sorted(labels):
        label, day = ticks[i]
        parts.append(
            f'<text x="{x(i)}" y="395" text-anchor="middle" font-weight="bold">{escape(label)}</text>'
        )
        parts.append(
            f'<text x="{x(i)}" y="420" text-anchor="middle" fill="{muted}" font-size="14">{day}</text>'
        )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"
