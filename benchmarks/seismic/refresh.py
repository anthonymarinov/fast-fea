"""Publish a complete checked benchmark run and keep the README in sync."""

import argparse
import hashlib
import math
import statistics
from datetime import date
from pathlib import Path

import lab_results
import parallel
import tower_results
import trend
from measure import HERE, ROOT, require
from opensees_compare import read, save
from suite_profile import digest, response_hash, verify_trials

RESULTS = HERE / "results"
SNAPSHOT = RESULTS / "current.json"
README = ROOT / "README.md"
START = "<!-- seismic-benchmarks:start -->"
END = "<!-- seismic-benchmarks:end -->"
SINGLES = {
    "recorded": "5 stories, Ridgecrest",
    "single-long": "12 stories, three pulses",
    "recorded-frame": "12 stories, Ridgecrest",
    "single-wide": "48 stories, one pulse",
}
SUITES = {"wide": "4 × 48-story motions", "long": "11 × 12-story motions"}
METHODS = {"cpu": "elastic_condensed", "cuda": "cuda_sparse"}
BUILDS = ("baseline", "current")


def source_digest():
    """Detect solver changes without building CUDA or requiring a Git checkout."""
    inputs = [
        "Cargo.toml",
        "Cargo.lock",
        "build.rs",
        "src/main.rs",
        "src/structure/**/*.rs",
        "crates/mechanics/Cargo.toml",
        "crates/mechanics/src/**/*.rs",
        "kernels/Cargo.toml",
        "kernels/Cargo.lock",
        "kernels/src/**/*.rs",
    ]
    h = hashlib.sha256()
    for pattern in inputs:
        for path in sorted(ROOT.glob(pattern)):
            h.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
            h.update(bytes.fromhex(digest(path)))
    return h.hexdigest()


def timings(trials):
    require(len(trials) >= 3, "need at least three unprofiled trials per method")
    times = [t["solver_wall_s"] for t in trials]
    checked = [t["checked_wall_s"] for t in trials]
    require(
        all(0 < a <= b and math.isfinite(b) for a, b in zip(times, checked, strict=True)),
        "invalid process or checked time",
    )
    return {"process_s": times, "checked_s": checked}


def single(folder, data, key):
    # Freeze the inputs and numerical outputs of the independent OpenSees
    # comparison. A changed response needs a fresh comparison before publication.
    ref = read(RESULTS / f"pivots-{key}.json")
    require(
        data["model_sha256"] == ref["model_sha256"]
        and data["reference_sha256"] == ref["archive_response_sha256"]
        and data["newton"] == "modified"
        and data["cpu_control"] == "elastic_condensed",
        f"changed input or strategy in {folder}",
    )
    deck = folder / "run-0-cuda_sparse.json"
    require(digest(deck) == ref["suite_sha256"], "different input motion")
    expected = read(deck)
    result = {"affinity": data["affinity"]}
    for backend, method in METHODS.items():
        expected["cases"][0]["input"]["linear_solver"] = method.removeprefix("cuda_")
        (control,) = [
            r for r in ref["fast_fea"] if r["solver"] == method and r["newton"] == "modified"
        ]
        for build in BUILDS:
            label = ("baseline_" if build == "baseline" else "") + method
            trials = [t for t in data["runs"] if t["solver"] == label]
            entry = timings(trials)
            entry["host_cpu_s"] = [t["host_cpu_s"] for t in trials]
            (profile,) = [t for t in data["profiles"] if t["solver"] == label]
            for i, t in enumerate([*trials, profile]):
                prefix = "profile" if t is profile else f"run-{i}"
                path = folder / f"{prefix}-{label}"
                suite = path.with_suffix(".json")
                expected["cases"][0]["input"]["profile"] = t is profile
                require(
                    digest(suite) == t["suite_sha256"] and read(suite) == expected,
                    "changed trial input",
                )
                manifest = read(path / "manifest.json")
                (status,) = manifest["cases"]
                require(
                    manifest["workers"] == 1
                    and manifest["backend"] == backend
                    and manifest["failed"] == 0
                    and status["status"] == "ok"
                    and status["id"] == expected["cases"][0]["id"]
                    and status["file"] == "case-0000.json",
                    "invalid single-motion manifest",
                )
                file = path / "case-0000.json"
                require(digest(file) == t["case_file_sha256"], f"changed output in {folder}")
                record = read(file)
                require(
                    record["linear_solver"] == method
                    and record["newton"] == "modified"
                    and (record["profile"] is not None) == (t is profile)
                    and "full_retry" not in (record["gpu"] or {})
                    and response_hash(record) == control["response_sha256"],
                    f"unverified response in {path}",
                )
            entry["setup_s"] = manifest["setup_s"]
            entry["phases"] = record["profile"]
            if "cuda_context_s" in manifest:
                entry.update({k: manifest[k] for k in ("cuda_context_s", "cuda_context_wait_s")})
            entry["response_sha256"] = control["response_sha256"]
            result[f"{build}_{backend}"] = entry
    return result


def verified_suite(key, control, backend):
    if key != "wide":
        return control["current_" + backend]["response_sha256"]
    # Two six-correction histories changed with compensated increments.
    # Keep the old numerical controls for the previous release. The new
    # fingerprints come from direct checks against the same OpenSees data.
    verified = read(RESULTS / "tower-wide.json")
    for field in ("model_sha256", "reference_sha256", "suite_sha256", "cuda_suite_sha256"):
        require(verified[field] == control[field], "changed 48-story control")
    row = verified[backend]
    require(
        len(row["errors"]) == len(row["response_sha256"]) == 4
        and all(0 <= r["normalized_error"] <= 1e-4 for r in row["errors"]),
        "invalid 48-story validation",
    )
    return row["response_sha256"]


def suite(folder, data, key):
    ref = read(RESULTS / "pivots-suites.json")[key]
    control = ref["fair"]
    workers = ref["workers"]
    require(
        data["model_sha256"] == control["model_sha256"]
        and data["reference_sha256"] == control["reference_sha256"]
        and data["motions"] == workers,
        "different suite or reference",
    )
    result = {"workers": workers}
    for backend, method in METHODS.items():
        path = folder / f"{backend}-suite.json"
        field = "cuda_suite_sha256" if backend == "cuda" else "suite_sha256"
        require(digest(path) == data[field] == control[field], "changed suite input")
        cases = read(path)["cases"]
        expected = verified_suite(key, control, backend)
        for build in BUILDS:
            audit = verify_trials(folder, data, cases, workers, backend, builds=(build,))
            allowed = [expected]
            if build == "baseline":
                allowed.append(control[f"current_{backend}"]["response_sha256"])
            require(audit["response_sha256"] in allowed, "changed suite responses")
        result[backend + "_response_sha256"] = expected
        for build in BUILDS:
            trials = [r for r in data["runs"] if r["build"] == build and r["backend"] == backend]
            require(
                all(
                    t["solver"] == method and t["workers"] == workers and t["case_file_sha256"]
                    for t in trials
                ),
                "wrong method or concurrency",
            )
            result[f"{build}_{backend}"] = timings(trials)
    return result


def collect(root, machine, binary):
    source = (root / "source.sha256").read_text().strip()
    require(source == source_digest(), "solver changed during benchmarking")
    report = {
        "date": date.today().isoformat(),
        "machine": machine,
        "source_sha256": source,
        "binary_sha256": digest(binary),
        "cases": {},
    }
    for key in [*SINGLES, *SUITES]:
        folder = root / (key if key in SINGLES else "suite-" + key)
        data = read(folder / "results.json")
        for field in ("binary_sha256", "baseline_sha256"):
            require(report.setdefault(field, data[field]) == data[field], "mixed benchmark builds")
        require(digest(folder / "model.json") == data["model_sha256"], "changed model")
        entry = (single if key in SINGLES else suite)(folder, data, key)
        entry["model_sha256"] = data["model_sha256"]
        entry["reference_sha256"] = data["reference_sha256"]
        entry["experiment_sha256"] = digest(folder / "results.json")
        report["cases"][key] = entry
    report["parallel"] = parallel.audit(root / "parallel")
    return report


def reference_time(key, case):
    """Bind the snapshot to its verified model, reference histories and CPU control."""
    if key in SINGLES:
        ref = read(RESULTS / f"pivots-{key}.json")
        require(
            case["model_sha256"] == ref["model_sha256"]
            and case["reference_sha256"] == ref["archive_response_sha256"],
            "changed reference",
        )
        for backend, method in METHODS.items():
            (target,) = [
                r for r in ref["fast_fea"] if r["solver"] == method and r["newton"] == "modified"
            ]
            require(
                all(
                    case[f"{build}_{backend}"]["response_sha256"] == target["response_sha256"]
                    for build in BUILDS
                ),
                "unexpected single-motion response",
            )
        runs = ref["opensees"]
        require(
            len(runs) == (3 if key == "single-long" else 1)
            and all(
                r["opensees"] == "3.8.0"
                and r["response_sha256"] == case["reference_sha256"]
                and r["algorithm"] == "Newton"
                and r["system"] == "UmfPack"
                and r["threads"] == 8
                and r["numberer"] == "RCM"
                for r in runs
            ),
            "unexpected OpenSees configuration",
        )
        return statistics.median(r["wall_s"] for r in runs)
    ref = read(RESULTS / f"forces-{key}-comparison.json")
    checked = read(RESULTS / "pivots-suites.json")[key]["fair"]
    require(
        case["workers"] == ref["workers"] == ref["motions"] == len(ref["opensees"])
        and all(
            r["opensees"] == "3.8.0"
            and r["algorithm"] == "Newton"
            and r["model_sha256"] == case["model_sha256"]
            for r in ref["opensees"]
        )
        and case["model_sha256"] == checked["model_sha256"]
        and case["reference_sha256"]
        == ref["opensees_response_sha256"]
        == checked["reference_sha256"],
        "changed suite or concurrency",
    )
    for backend in METHODS:
        require(
            case[backend + "_response_sha256"] == verified_suite(key, checked, backend),
            "unexpected suite response",
        )
    return ref["opensees_wall_s"]


def seconds(t, other):
    return f"**{t:.3f}**" if t <= other else f"{t:.3f}"


def render(report):
    cases = report["cases"]
    require(set(cases) == set(SINGLES) | set(SUITES), "incomplete benchmark snapshot")
    require(report["binary_sha256"] != report["baseline_sha256"], "identical builds")
    counts = set()
    rows = []
    for key, name in {**SINGLES, **SUITES}.items():
        case = cases[key]
        for backend in METHODS:
            for build in BUILDS:
                entry = case[f"{build}_{backend}"]
                times = entry["process_s"]
                require(len(times) >= 3, "insufficient repeats")
                counts.add(len(times))
                require(
                    all(
                        0 < t <= c and math.isfinite(c)
                        for t, c in zip(times, entry["checked_s"], strict=True)
                    ),
                    "invalid timing",
                )
        cpu, cuda = (statistics.median(case["current_" + b]["process_s"]) for b in METHODS)
        ops = reference_time(key, case)
        require(0 < ops < math.inf, "invalid reference time")
        rows.append(f"| {name} | {ops:.2f} | {seconds(cpu, cuda)} | {seconds(cuda, cpu)} |")
    require(len(counts) == 1, "unequal repeats")
    return "\n".join(
        [
            START,
            "",
            "### Earthquake benchmarks",
            "",
            *tower_results.readme(read(tower_results.RESULT)),
            *lab_results.readme(),
            "#### Repeated frame benchmarks",
            "",
            f"Times are seconds from launch to exit, including gravity and history output. Fast-FEA values in this table are medians of {counts.pop()} runs on {report['machine']} ({report['date']}). **Bold** marks the faster Fast-FEA backend.",
            "",
            "| Frame and motion | OpenSees CPU | Fast-FEA CPU | Fast-FEA hybrid CUDA |",
            "|---|---:|---:|---:|",
            *rows,
            "",
            "The December 2026 OpenSees 3.8.0 controls used Newton and UmfPack on a Ryzen 7 3700X. The first four rows averaged about one busy core with eight threads requested. The three-pulse row has three OpenSees timings. Other rows have one each. Concurrent suites used one OpenSees process or one Fast-FEA worker per motion.",
            "",
            "The current build used modified Newton with `elastic_condensed` on CPU or `sparse` on CUDA. The comparison with OpenSees includes algorithm and implementation differences. Independent verification runs outside the timer.",
            "",
            "#### Four histories in parallel",
            "",
            "Both solvers get the same four CPU cores. Fast-FEA runs four workers in one process, with one GPU for hybrid CUDA. OpenSees runs four CPU processes with one thread each. Times cover the **whole batch**. The size sweep shows medians of three launches per solver and size. The build history compares Fast-FEA medians of three launches with one OpenSees run on the original workstation.",
            "",
            "![Four copies of the 12-story Ridgecrest analysis by build, compared with a fixed four-process OpenSees control.](benchmarks/seismic/results/parallel-history.svg)",
            "",
            "The first six executables were replayed on 24 December 2026. Labels show original build dates at equal spacing. The [December 25 repeat](benchmarks/seismic/RESIDENT.md#small-frame-timing-check) checks the effect of other workloads sharing the four cores. **Elastic CPU** marks the switch from LU to an elastic Cholesky anchor. [Trials and build hashes](benchmarks/seismic/results/history.json)",
            "",
            "![Whole-batch seconds for CPU, hybrid CUDA and four OpenSees processes as the frame grows from 3 to 48 stories.](benchmarks/seismic/results/frame-scaling.svg)",
            "",
            "The size sweep holds the four distinct synthetic motions, time grid and six-by-six bay layout fixed. Each step doubles the story count. [Matched workloads, timings and limitations](benchmarks/seismic/PARALLEL.md) · [OpenSees runs](benchmarks/seismic/results/parallel-controls.json) · [Repeats](benchmarks/seismic/results/parallel-repeats.json)",
            "",
            "<details>",
            "<summary>Single-history latency on the 12-story Ridgecrest frame</summary>",
            "",
            "![Seconds for one Ridgecrest history. OpenSees used about one CPU core with eight threads requested.](benchmarks/seismic/results/ridgecrest-history.svg)",
            "",
            "This measures one analysis per launch. The single OpenSees control used about one busy CPU core. [Build changes](benchmarks/seismic/ROWS.md) · [Thread study](benchmarks/seismic/PIVOTS.md)",
            "",
            "</details>",
            "",
            "The repeated frame benchmarks have localized yielding. Only the Ridgecrest rows in that table use recorded ground motion. A [separate three-station study](benchmarks/seismic/INITIAL_STRESS.md) tests an optional solver on 96 yielding hinges. Project validation remains open.",
            "",
            "[Timings and profiles](benchmarks/seismic/results/current.json) · [OpenSees controls](benchmarks/seismic/PIVOTS.md) · [Suite controls](benchmarks/seismic/FORCES.md) · [Refresh these results](benchmarks/seismic/SETUP.md#refresh-the-readme)",
            "",
            END,
        ]
    )


def replace_block(text, block):
    require(
        text.count(START) == text.count(END) == 1 and text.index(START) < text.index(END),
        "missing or duplicate benchmark markers",
    )
    return text[: text.index(START)] + block + text[text.index(END) + len(END) :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--collect", type=Path, help="Validate paired runs, save snapshot and update README"
    )
    modes.add_argument(
        "--write", action="store_true", help="Regenerate the README from the checked snapshot"
    )
    parser.add_argument("--machine", help="CPU and GPU for a new snapshot")
    parser.add_argument("--binary", type=Path, help="Current release executable for --collect")
    parser.add_argument(
        "--label", help="Short chart label for the new build (defaults to its binary hash)"
    )
    args = parser.parse_args()
    require(not args.label or args.collect, "--label only applies to a measured update")
    require(
        bool(args.collect) == bool(args.machine) == bool(args.binary),
        "supply --machine and --binary with --collect",
    )
    report = collect(args.collect, args.machine, args.binary) if args.collect else read(SNAPSHOT)
    require(
        report["source_sha256"] == source_digest(),
        "solver changed, rerun benchmarks/seismic/refresh.sh",
    )
    if args.label:
        report["label"] = args.label
    history = read(trend.HISTORY)
    if args.collect:
        history = trend.update(history, report)
    charts = {trend.CHART: trend.render(history, report), **trend.parallel_charts(history, report)}
    charts[tower_results.CHART] = tower_results.chart(
        read(tower_results.RESULT)["giant"]["response"]
    )
    original = README.read_text()
    updated = replace_block(original, render(report))
    if args.collect:
        save(SNAPSHOT, report)
        save(trend.HISTORY, history)
    if args.collect or args.write:
        for path, chart in charts.items():
            path.write_text(chart)
        README.write_text(updated)
    else:
        for path, chart in charts.items():
            require(
                path.read_text() == chart,
                f"stale earthquake chart {path.name}, run refresh.py --write",
            )
        require(original == updated, "stale earthquake benchmarks, run refresh.py --write")


if __name__ == "__main__":
    main()
