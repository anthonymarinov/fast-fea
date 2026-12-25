"""Portable tests for the column evidence and independent deterioration check."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import cyclic
import cyclic_tower
from tower_audit import check_hinges


class CyclicEvidence(unittest.TestCase):
    def test_frozen_split_and_missing_or_inconsistent_controls(self):
        archive = json.loads(cyclic.RESULT.read_bytes())
        cyclic.verify(archive)
        for change in [
            lambda d: d["records"].pop(),
            lambda d: d["records"].reverse(),
            lambda d: d["parameters"].update(capacity_rad=0.26),
            lambda d: d["records"][5].update(sha256=d["records"][2]["sha256"]),
            lambda d: d["records"][8]["result"].update(prefix_samples=500),
            lambda d: d["records"][4]["deteriorating"].update(k_nm_per_rad=1.0),
            lambda d: d["records"][5]["result"].update(relative_l2=float("nan")),
            lambda d: d["records"][5]["max_difference"].update(moment_nm=0.001),
        ]:
            bad = copy.deepcopy(archive)
            change(bad)
            with self.assertRaises(ValueError):
                cyclic.verify(bad)

    def test_medians_include_regressions(self):
        archive = json.loads(cyclic.RESULT.read_bytes())
        held = [r for r in archive["records"] if r["program"] == "transfer"]
        a, b = [cyclic.summarize([r[law] for r in held]) for law in ("result", "deteriorating")]
        self.assertEqual(len(held), 9)
        self.assertAlmostEqual(a["history"], 0.780, places=3)
        self.assertAlmostEqual(b["history"], 0.400, places=3)
        self.assertGreater(b["peak"], a["peak"])
        self.assertLess(b["work"], a["work"])

    def test_split_and_offset_correction_ignore_later_moments(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "s.txt"
            for later in [-10, 10000]:
                path.write_text(f"header\n0.1 1 0\n0.101 2 0\n0.116 10 0\n0.0 {later} 0\n")
                rot, mom, split, k, strength = cyclic.measurements(path)
                self.assertEqual(split, 3)
                self.assertEqual(rot[0], 0)
                self.assertEqual(mom[0], 0)
                self.assertAlmostEqual(k, 1e6)
                self.assertEqual(strength, 9000)

    def test_independent_energy_and_rotations_at_reversal_across_both_knots(self):
        # Perfect plasticity. Yield at 0.1 rad, soften from 0.2 to 0.3.
        # Moving to 0.4 expends .1 + .075 + .05 in sliding and .025 in
        # released energy. The reversal adds .3 at residual strength.
        loss = {"onset_rad": 0.1, "capacity_rad": 0.2, "residual_fraction": 0.5}
        model = {
            "springs": [{"id": "s", "k": 10, "yield_moment": 1, "b": 0, "deterioration": loss}]
        }
        spring = {
            "rotation_rad": [0, 0.4, 0.35, -0.4],
            "moment_nm": [0, 0.5, 0.25, -0.5],
            "cumulative_plastic_rad": [0, 0.3, 0.3, 0.9],
            "dissipated_j": [0, 0.25, 0.25, 0.55],
            "first_yield_s": 1,
        }
        h = {"time_s": [0, 1, 2, 3], "springs": {"s": spring}}
        errors = {}
        check_hinges(model, h, errors)
        self.assertLess(max(errors.values()), 1e-14)
        spring["cumulative_plastic_rad"][2] = 0.29
        with self.assertRaisesRegex(ValueError, "plastic rotation"):
            check_hinges(model, h, {})

    def test_tower_pair_rejects_changed_grids_missing_work_and_energy_mismatch(self):
        archive = json.loads(cyclic_tower.RESULT.read_bytes())
        binary = archive["final"]["binary_sha256"]
        cyclic_tower.verify_pair(archive, binary)
        for change in [
            lambda d: d.update(fine=d["final"]),
            lambda d: d["fine"]["cuda"].update(dissipated_j=1),
            lambda d: d["fine"]["cuda"]["gpu"].update(resident_loads=0),
            lambda d: d["final"]["cuda"].update(yielded_sha256="swapped"),
            lambda d: d["final"]["cpu"]["audit"].update(plastic_work_j=0.01),
        ]:
            bad = copy.deepcopy(archive)
            change(bad)
            with self.assertRaises(ValueError):
                cyclic_tower.verify_pair(bad, binary)

    def test_refinement_preserves_two_component_input_and_duration(self):
        data = {"dt_s": 0.01, "ground_xy_m_s2": [[0, 0], [2, -8], [4, 10]]}
        deck = {"cases": [{"input": data}]}
        fine = cyclic_tower.refine(deck)["cases"][0]["input"]
        self.assertEqual(fine["ground_xy_m_s2"], [[0, 0], [1, -4], [2, -8], [3, 1], [4, 10]])
        self.assertEqual(data["dt_s"], 0.01)
        self.assertEqual(fine["dt_s"], 0.005)
        self.assertEqual(fine["ground_xy_m_s2"][::2], data["ground_xy_m_s2"])

    @unittest.skipUnless(importlib.util.find_spec("openseespy"), "requires OpenSeesPy")
    def test_steel01_cannot_be_silently_substituted(self):
        import reference

        with self.assertRaisesRegex(ValueError, "Steel01"):
            reference.build({"springs": [{"deterioration": cyclic.PARAMETERS}]})
