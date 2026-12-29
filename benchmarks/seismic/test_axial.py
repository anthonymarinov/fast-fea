"""Tests for the independent axial stress integration and the frozen column cohort."""

import copy
import gzip
import json
import math
import unittest

import axial
from measure import ROOT


class Axial(unittest.TestCase):
    def test_arbitrary_rectangle_has_parabolic_interaction(self):
        shape = {
            "depth_m": 0.4,
            "flange_width_m": 0.2,
            "flange_thickness_m": 0.06,
            "web_thickness_m": 0.2,
            "flange_yield_pa": 300e6,
            "web_yield_pa": 300e6,
        }
        squash = 0.4 * 0.2 * 300e6
        for fraction in (0, 0.1, 0.69, 0.7, 0.71, 0.95):
            m = axial.plastic_moment(dict(shape, compression_n=fraction * squash))
            self.assertAlmostEqual(m, squash * 0.4 / 4 * (1 - fraction**2), places=7)
        for p in [-1, 1.01 * squash, math.nan]:
            with self.assertRaises(ValueError):
                axial.plastic_moment(dict(shape, compression_n=p))

    def test_open_sees_frame_straddles_web_and_flange(self):
        with gzip.open(ROOT / "tests/reference/seismic/axial-frame.json.gz") as stream:
            data = json.load(stream)
        regimes = set()
        for hinge in data["model"]["springs"]:
            self.assertNotIn("yield_moment", hinge)
            s = hinge["axial_interaction"]
            web = (
                (s["depth_m"] - 2 * s["flange_thickness_m"])
                * s["web_thickness_m"]
                * s["web_yield_pa"]
            )
            regimes.add(s["compression_n"] > web)
            self.assertAlmostEqual(axial.plastic_moment(s), data["capacities"][hinge["id"]])
        self.assertEqual(regimes, {True, False})

    def test_preserve_regressions_and_zero_load_controls(self):
        report = axial.verify(json.loads(axial.RESULT.read_bytes()))
        all_tests = report["summary"]
        self.assertEqual(
            [all_tests["compressed"][k] for k in ("improved", "worse", "tied")], [56, 31, 5]
        )
        key = "median_abs_peak_error"
        self.assertAlmostEqual(all_tests["compressed"][key], 0.1438551, places=6)
        cyclic = axial.summarize([r for r in report["records"] if r["protocol"] != "Monotonic"])
        self.assertGreater(cyclic["compressed"][key], cyclic["bilinear"][key])
        self.assertGreater(all_tests["combined"][key], all_tests["deteriorating"][key])
        self.assertLess(
            cyclic["compressed"]["median_relative_l2"], cyclic["bilinear"]["median_relative_l2"]
        )

    def test_reject_missing_tests_or_corrupt_predictions(self):
        report = json.loads(axial.RESULT.read_bytes())
        for change in [
            lambda d: d["records"].pop(),
            lambda d: d["records"][1].update(sha256="wrong"),
            lambda d: d["records"][1]["bilinear"].update(peak_nm=1),
            lambda d: d["records"][1]["combined"].update(relative_l2=math.nan),
            lambda d: d["records"][0].update(replay_max_abs_nm=0.2),
            lambda d: d["summary"]["compressed"].update(worse=0),
            lambda d: d["parameters"].update(residual_fraction=0.5),
        ]:
            bad = copy.deepcopy(report)
            change(bad)
            with self.assertRaises(ValueError):
                axial.verify(bad)
