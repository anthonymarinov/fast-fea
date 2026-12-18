"""Negative controls for the same verification gate that admits timed histories."""

import copy
import math
import unittest

from measure import ROOT, check
from scale import generate, read_reference, recorded, recorded_frame, single_reference
from throughput import motions


class ArchivedFrame(unittest.TestCase):
    def test_recorded_frame_keeps_the_original_channels_and_its_own_loads(self):
        _, original, _ = recorded()
        model, suite = recorded_frame(12, 6)
        expected, synthetic = generate(12, 6)
        self.assertEqual(model, expected)
        case = suite["cases"][0]
        for key in ("dt_s", "ground_xy_m_s2", "scale_xy", "residual_window_s"):
            self.assertEqual(case["input"][key], original["cases"][0]["input"][key])
        for key in ("watch", "drifts", "story_cuts", "gravity", "rayleigh"):
            self.assertEqual(case["input"][key], synthetic["cases"][0]["input"][key])
        self.assertRaisesRegex(ValueError, "specify both", recorded_frame, None, 6)
        self.assertRaisesRegex(ValueError, "specify both", recorded_frame, 12, None)
        path = ROOT / "tests/reference/seismic/frame-12-6-ridgecrest.json.gz"
        ref = read_reference(path)
        self.assertEqual(ref["opensees"], "3.8.0")
        self.assertEqual(ref["model"], model)
        self.assertEqual(ref["case"], case)

    def test_wide_frame_matches_the_generator(self):
        path = ROOT / "tests/reference/seismic/frame-48-8.json.gz"
        reference = read_reference(path)
        model, suite = generate(48, 8)
        self.assertEqual(reference["model"], model)
        cases = motions(suite["cases"][0])[:4]
        self.assertEqual(reference["cases"], cases)
        self.assertEqual(set(reference["responses"]), {case["id"] for case in cases})
        self.assertEqual(
            single_reference(path, cases[0])["response"], reference["responses"]["pulse"]
        )
        cases[0]["input"]["dt_s"] *= 2
        self.assertRaisesRegex(ValueError, "mismatched reference", single_reference, path, cases[0])
        self.assertEqual(reference["opensees"], "3.8.0")


class HistoryGate(unittest.TestCase):
    def setUp(self):
        self.target = {
            "joints": {
                "roof": {
                    "u": [[0.0] * 6, [0.02, 0.0, 0.0, 0.0, 0.0, 0.0]],
                    "absolute_xy_m_s2": [[0.0, 0.0], [0.4, -0.2]],
                }
            },
            "drifts": [[[0.0, 0.0], [0.005, 0.0]]],
            "story_shears": {"base": [[0.0, 0.0], [120.0, -10.0]]},
            "springs": {"hinge": [[0.0, 0.0], [0.001, -12.0]]},
        }
        energy = {
            "input_j": 0.0,
            "internal_work_j": 0.0,
            "damping_j": 0.0,
            "kinetic_j": 0.0,
            "balance_j": 0.0,
        }
        self.history = {
            "time_s": [0.0, 0.01],
            "energy": [energy.copy(), energy.copy()],
            "joints": copy.deepcopy(self.target["joints"]),
            "drifts": [{"xy": copy.deepcopy(self.target["drifts"][0])}],
            "story_shears": {"base": {"xy_n": [[0.0, 0.0], [120.0, -10.0]]}},
            "springs": {
                "hinge": {
                    "moment_nm": [0.0, -12.0],
                    "rotation_rad": [0.0, 0.001],
                    "dissipated_j": [0.0, 0.01],
                }
            },
        }
        self.record = {
            "steps": 1,
            "cutbacks": [],
            "history": self.history,
            "accepted": [{"dt_s": 0.01, "time_s": 0.01, "residual_inf": 0.0}],
        }

    def verify(self):
        return check(self.record, self.target, 2, 0.01)

    def test_signed_sample_matches(self):
        self.assertEqual(self.verify()["normalized_error"], 0.0)

    def test_inverted_shear(self):
        self.history["story_shears"]["base"]["xy_n"][1][1] *= -1
        self.assertRaisesRegex(ValueError, "absolute error", self.verify)

    def test_missing_channels_in_either_direction(self):
        for key in ("joints", "springs", "story_shears", "drifts"):
            for source in (self.target, self.history):
                with self.subTest(key=key, reference=source is self.target):
                    saved = source[key]
                    source[key] = type(saved)()
                    self.assertRaisesRegex(ValueError, "channel mismatch", self.verify)
                    source[key] = saved

    def test_matching_but_incomplete_vectors(self):
        for source in (self.target, self.history):
            for sample in source["joints"]["roof"]["u"]:
                sample.pop()
        self.assertRaisesRegex(ValueError, "component count", self.verify)

    def test_short_hinge_reference(self):
        self.target["springs"]["hinge"].pop()
        self.assertRaisesRegex(ValueError, "sample count", self.verify)

    def test_failed_or_hidden_substeps(self):
        self.record["accepted"][0]["dt_s"] /= 2
        self.assertRaisesRegex(ValueError, "accepted step", self.verify)
        self.record["cutbacks"].append({"time_s": 0.005})
        self.assertRaisesRegex(ValueError, "step grid", self.verify)

    def test_work_violations(self):
        self.history["springs"]["hinge"]["dissipated_j"][-1] = -1.0
        self.assertRaisesRegex(ValueError, "dissipation", self.verify)
        self.history["energy"][-1]["balance_j"] = -1e-4
        self.assertRaisesRegex(ValueError, "imbalance", self.verify)

    def test_nonfinite_data(self):
        self.history["joints"]["roof"]["u"][1][0] = math.nan
        self.assertRaisesRegex(ValueError, "absolute error", self.verify)
        self.history["energy"][-1]["kinetic_j"] = math.inf
        self.assertRaisesRegex(ValueError, "nonfinite work", self.verify)


if __name__ == "__main__":
    unittest.main()
