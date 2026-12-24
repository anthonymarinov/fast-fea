"""Cross-check 11 unscaled FEMA P-695 pairs and prepare nonlinear time histories."""

import argparse
import itertools
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import stations
from measure import require
from opensees_compare import launch, record_trial, reference, save
from suite_profile import digest

# HB-Risk Far-Field Set, original PEER-NGA and sorted unscaled accelerations.
ORIGINAL = "340ea47176323c363634b456c317e553dbcfced503f3e82827355a23145b9638"
SORTED = "4b27774cafba4cef394fcda21a037ac08a452b3006e5899daddc47dd8d832b42"
# Tables A-4A and A-4C. Use one pair per event, in the listed component order.
PAIRS = {
    "12011": ("Northridge", "NORTHR/MUL009", "MUL279", 2999, 0.010),
    "12041": ("Duzce", "DUZCE/BOL000", "BOL090", 5590, 0.010),
    "12052": ("Hector Mine", "HECTOR/HEC000", "HEC090", 4531, 0.010),
    "12071": ("Kobe", "KOBE/NIS000", "NIS090", 4096, 0.010),
    "12081": ("Kocaeli", "KOCAELI/DZC180", "DZC270", 5437, 0.005),
    "12091": ("Landers", "LANDERS/YER270", "YER360", 2200, 0.020),
    "12101": ("Loma Prieta", "LOMAP/CAP000", "CAP090", 7991, 0.005),
    "12122": ("Superstition Hills", "SUPERST/B-POE270", "B-POE360", 2230, 0.010),
    "12132": ("Cape Mendocino", "CAPEMEND/RIO270", "RIO360", 1800, 0.020),
    "12151": ("San Fernando", "SFERN/PEL090", "PEL180", 2800, 0.010),
    "12171": ("Friuli", "FRIULI/A-TMZ000", "A-TMZ270", 7269, 0.005),
}


def extract(source, sorted_files, key):
    _, a, b, count, dt = PAIRS[key]
    channels = []
    for j, name in enumerate((a, a.split("/")[0] + "/" + b), 1):
        raw = source.read(
            f"ATC-63_Far-Field_GroundMotionAccelTextFiles_Unscaled_Original/{name}.AT2"
        )
        rows = raw.decode("ascii").splitlines()
        require(
            "UNITS OF G" in rows[2]
            and int(rows[3].split()[0]) == count
            and float(rows[3].split()[1]) == dt,
            "wrong units or grid",
        )
        values = list(map(float, " ".join(rows[4:]).split()))
        independent = sorted_files.read(
            f"ATC-63_Far-Field_GroundMotionAccelTextFiles_Unscaled_Sorted/SortedEQFile_({key}{j}).txt"
        )
        require(
            len(values) == count
            and all(map(math.isfinite, values))
            and values == list(map(float, independent.split())),
            "different or incomplete components",
        )
        channels.append(values)
    return [[0.0, 0.0]] + [[x * 9.80665, y * 9.80665] for x, y in zip(*channels, strict=True)]


def motions(root):
    src, other = root / "records.zip", root / "sorted.zip"
    require(digest(src) == ORIGINAL and digest(other) == SORTED, "changed ground motion archives")
    with zipfile.ZipFile(src) as source, zipfile.ZipFile(other) as files:
        return {k: extract(source, files, k) for k in PAIRS}


def halve_step(xy):
    """Preserve every original sample and the piecewise linear load."""
    refined = [xy[0]]
    for a, b in itertools.pairwise(xy):
        refined.extend(([0.5 * (a[j] + b[j]) for j in range(2)], b))
    return refined


def inputs(records, *, native=False):
    model, deck = stations.generate()
    template = deck["cases"][0]["input"]
    template.pop("residual_window_s", None)
    deck["cases"] = []
    for key, xy in records.items():
        dt = PAIRS[key][-1]
        if not native and dt == 0.020:
            xy = halve_step(xy)
            dt = 0.010
        data = dict(
            template,
            dt_s=dt,
            ground_xy_m_s2=xy,
            scale_xy=[1.0, 1.0],
            linear_solver="sparse",
            newton="initial_stress",
            equilibrium_rtol=1e-12,
        )
        deck["cases"].append({"id": "ff-" + key, "kind": "history", "input": data})
    return model, deck


def controls(folder, model, deck, workers):
    folder.mkdir(parents=True, exist_ok=False)
    model_path = folder / "model.json"
    save(model_path, model)
    jobs = []
    for case in deck["cases"]:
        path = folder / (case["id"] + ".json")
        save(path, {"version": 1, "cases": [case]})
        jobs.append((model_path, path, "Newton", folder / case["id"], 30))
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(launch, *args, threads=1) for args in jobs]
        elapsed = [f.result() for f in futures]
    wall = perf_counter() - start
    report = {"workers": workers, "wall_s": wall, "trials": []}
    for args, case, t in zip(jobs, deck["cases"], elapsed, strict=True):
        _, path, method, out, _ = args
        record_trial(model_path, path, method, out, t)
        trial, _ = reference(out, model_path, path, case)
        report["trials"].append(dict(trial, id=case["id"]))
    report["busy_cores"] = sum(t["timing"]["history_cpu_s"] for t in report["trials"]) / wall
    save(folder / "control.json", report)
    print(folder, wall, report["busy_cores"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--native", action="store_true", help="Reproduce the unrefined OpenSees convergence test"
    )
    args = parser.parse_args()
    model, suite = inputs(motions(args.source), native=args.native)
    controls(args.out, model, suite, 4)
    save(args.out / "suite.json", suite)
