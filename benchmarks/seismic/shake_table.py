"""RWTH two-storey experiment. Identify on white noise, score 12 separate earthquakes.

Scientific dependencies are optional. See SHAKE_TABLE.md for data attribution,
the distinction between physical errors and numerical checks, and reproduction.
"""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from cases import oscillator
from measure import require
from suite_profile import digest

ARCHIVE = "ec982c1c9ef30f8f56e903327c65c76899d8d5c9a53c18602f3b08404ac57060"
TRAIN = "5_WN_1-50.csv"
# Names as deposited, including the spelling of Northridge.
TESTS = (
    "7_SanLorenzo.csv",
    "8_Quarantoli.csv",
    "9_Mirandola.csv",
    "10_Novi_di_Modena.csv",
    "11_Friuli.csv",
    "12_Kreta.csv",
    "13_Lefkada.csv",
    "14_Imperial_Valley.csv",
    "15_ChiChi.csv",
    "16_Kobe.csv",
    "17_LomaPrieta.csv",
    "18_Norhtridge.csv",
)
CONTROLS = {6: "6_WN_0p625-25.csv", 19: "19_WN_0p625-25.csv", 20: "20_WN_1-50.csv"}
COLUMNS = (
    "Time (s)",
    "Acc_0 (m/s2)",
    "Acc_1 (m/s2)",
    "Acc_2 (m/s2)",
    "Dis_0 (mm)",
    "Dis_1 (mm)",
    "Dis_2 (mm)",
)
DT = 0.0025
CHANNELS = ("floor1_m_s2", "roof_m_s2", "story1_mm", "story2_mm")


def read_capture(z, name):
    import numpy as np

    with z.open(name) as stream:
        header = stream.readline().decode("ascii").strip().split(",")
        require(all(header.count(k) == 1 for k in COLUMNS), "missing or duplicate instrument")
        values = np.loadtxt(stream, delimiter=",", usecols=[header.index(k) for k in COLUMNS])
    require(values.ndim == 2 and np.isfinite(values).all(), "invalid sample")
    require(np.max(abs(values[:, 0] - DT * np.arange(len(values)))) < 1e-9, "unexpected time grid")
    measured = values[:, 1:]
    return measured - measured.mean(axis=0)


def modes(parameters):
    import numpy as np
    from scipy.linalg import eigh

    k1, k2, ratio, alpha, beta = parameters
    m = np.diag([1, ratio])
    k = np.array([[k1 + k2, -k2], [-k2, k2]])
    lam, phi = eigh(k, m)
    participation = phi * (phi.T @ m @ np.ones(2))
    return lam, alpha + beta * lam, participation


def response(parameters, ground):
    """Independent modal digital filters for absolute acceleration and relative u."""
    import numpy as np
    from scipy import signal

    lam, damping, participation = modes(parameters)
    acc = np.zeros((len(ground), 2))
    u = np.zeros_like(acc)
    for w2, c, shape in zip(lam, damping, participation.T, strict=True):
        for numerator, channel in (([c, w2], acc), ([-1.0], u)):
            b, a = signal.bilinear(numerator, [1, c, w2], fs=1 / DT)
            channel += signal.lfilter(b, a, ground)[:, None] * shape
    return np.column_stack((acc, 1000 * u[:, 0], 1000 * (u[:, 1] - u[:, 0])))


def fit(white_noise):
    import numpy as np
    from scipy.optimize import least_squares

    def error(p):
        return (response(p, white_noise[:, 0])[:, :2] - white_noise[:, 1:3]).ravel()

    solution = least_squares(
        error,
        [1800, 4400, 2.0, 2.0, 1e-4],
        bounds=([100, 100, 0.1, 0.0, 0.0], [1e5, 1e5, 10.0, 15.0, 0.01]),
        x_scale="jac",
        ftol=1e-10,
    )
    require(solution.success and np.isfinite(solution.x).all(), "identification failed")
    return solution.x


def frame(parameters):
    """Two guided columns. k = 12 E Iz / h^3, with an arbitrary common mass scale."""
    k1, k2, ratio, _, _ = parameters
    model = oscillator()
    height = 0.0
    for i, (h, k, m) in enumerate(((2.02, k1, 1.0), (1.76, k2, ratio)), 1):
        height += h
        node = model["nodes"][i]
        node["xyz"][2] = height
        node["mass"][0] = 1000.0 * m
        member = model["members"][i - 1]
        section = member["section"]
        member["section"] = dict(section, iz=1000.0 * k * h**3 / (12 * section["e"]))
    return model


def solver(binary, root, parameters, ground):
    import numpy as np

    folder = root / "history"
    data = {
        "dt_s": DT,
        "ground_xy_m_s2": [[0.0, 0.0]] + [[x, 0.0] for x in ground],
        "rayleigh": list(parameters[-2:]),
        "watch": ["1", "2"],
        "drifts": [["0", "1"], ["1", "2"]],
    }
    case = {"kind": "history", "id": root.name, "input": data}
    path = root / "suite.json"
    path.write_text(json.dumps({"version": 1, "cases": [case]}, allow_nan=False))
    subprocess.run(
        [
            binary,
            "--analysis",
            "structure",
            "--backend",
            "cpu",
            "--threads",
            "1",
            "--model",
            root.parent / "model.json",
            "--suite",
            path,
            "--out",
            folder,
        ],
        check=True,
    )
    record = json.loads((folder / "case-0000.json").read_bytes())
    h = record["history"]
    require(
        not record["cutbacks"]
        and record["steps"] == len(ground)
        and h["time_s"] == [i * DT for i in range(len(ground) + 1)],
        "unexpected integration grid",
    )
    columns = [np.asarray(h["joints"][i]["absolute_xy_m_s2"])[1:, 0] for i in ("1", "2")]
    columns.extend(
        1000 * height * np.asarray(row["xy"])[1:, 0]
        for height, row in zip((2.02, 1.76), h["drifts"], strict=True)
    )
    return np.column_stack(columns)


def instruments(samples):
    import numpy as np

    # The displacement transducers have opposite polarity to the accelerometers.
    return np.column_stack(
        (samples[:, 1:3], samples[:, 3] - samples[:, 4], samples[:, 4] - samples[:, 5])
    )


def score(predicted, measured):
    import numpy as np

    require(
        predicted.shape == measured.shape
        and np.isfinite(predicted).all()
        and np.isfinite(measured).all(),
        "invalid comparison",
    )
    actual = np.abs(measured).max()
    peak = np.abs(predicted).max()
    require(actual > 0 and np.std(measured) > 0 and np.std(predicted) > 0, "flat channel")
    return {
        "measured_peak": float(actual),
        "predicted_peak": float(peak),
        "peak_error_pct": float(100 * (peak / actual - 1)),
        "relative_l2": float(np.linalg.norm(measured - predicted) / np.linalg.norm(measured)),
        "correlation": float(np.corrcoef(predicted, measured)[0, 1]),
    }


def verify_solver(predicted, reference):

    require(predicted.shape == reference.shape, "unaligned modal response")
    errors = abs(predicted - reference).max(axis=0)
    require((errors < [1e-7, 1e-7, 1e-6, 1e-6]).all(), f"modal disagreement {errors}")
    return errors.tolist()


def roof_peak_frequency(acceleration):
    """Descriptive spectrum of the response, not an estimate of a natural frequency."""
    from scipy.signal import welch

    frequency, power = welch(acceleration, fs=1 / DT, nperseg=8192, noverlap=6144)
    band = (frequency > 2) & (frequency < 6)
    return float(frequency[band][power[band].argmax()])


def run(archive, binary, out):
    import numpy as np
    import scipy

    with archive.open("rb") as file:
        require(hashlib.file_digest(file, "sha256").hexdigest() == ARCHIVE, "wrong RWTH archive")
    out.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        training = read_capture(z, TRAIN)
        p = fit(training)
        train_prediction = response(p, training[:, 0])
        train_metrics = {
            k: score(x, y)
            for k, x, y in zip(CHANNELS, train_prediction.T, instruments(training).T, strict=True)
        }
        # Freeze the deck before opening any earthquake output.
        deck = out / "model.json"
        deck.write_text(json.dumps(frame(p), indent=2, allow_nan=False) + "\n")
        result = {
            "source": "https://doi.org/10.5281/zenodo.14173245",
            "attribution": "Balaskas, Lenzen, Kolisch, Hoffmeister and Klinkel, RWTH Aachen. Derived scores, CC BY-SA 4.0. See SHAKE_TABLE.md.",
            "archive_sha256": ARCHIVE,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "binary_sha256": digest(binary),
            "model_sha256": digest(deck),
            "training": TRAIN,
            "training_samples": len(training),
            "parameters": p.tolist(),
            "frequency_hz": (np.sqrt(modes(p)[0]) / (2 * np.pi)).tolist(),
            "training_scores": train_metrics,
            "tests": [],
            "controls": [],
        }
        for number, name in [*enumerate(TESTS, 7), *CONTROLS.items()]:
            samples = read_capture(z, name)
            directory = out / str(number)
            directory.mkdir()
            ground = samples[:, 0]
            y = solver(binary, directory, p, ground)
            errors = verify_solver(y, response(p, ground))
            measured = instruments(samples)
            scores = {k: score(x, r) for k, x, r in zip(CHANNELS, y.T, measured.T, strict=True)}
            result["controls" if number in CONTROLS else "tests"].append(
                {
                    "protocol": number,
                    "file": name,
                    "samples": len(samples),
                    "modal_max_errors": errors,
                    "scores": scores,
                    "roof_band_peak_hz": {
                        "measured": roof_peak_frequency(measured[:, 1]),
                        "predicted": roof_peak_frequency(y[:, 1]),
                    },
                }
            )
            print(
                number,
                name,
                len(samples),
                round(scores["roof_m_s2"]["peak_error_pct"], 1),
                flush=True,
            )
    (out / "shake-table.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.archive, args.binary, args.out)
