"""Portable controls for the large model, record handling and independent audit."""

import gzip
import json
import math
import unittest
from unittest.mock import patch

import cyclic_tower
import events
import hinge_benchmark
import residual_benchmark as profiles
import tower
import tower_audit
from measure import ROOT
from tower_fixture import fixture


class Tower(unittest.TestCase):
    def test_gravity_geometry_axes_and_independent_equations(self):
        model, data = tower.generate()
        nodes = {n["id"]: n for n in model["nodes"]}
        members = {m["id"]: m for m in model["members"]}
        self.assertEqual((len(nodes), len(members), len(model["springs"])), (33530, 64365, 560))
        self.assertEqual(len(data["gravity"]), 35 * 37 * 25)
        self.assertEqual(len(data["drifts"]), 70)
        secondary = set()
        masters = set()
        equations = 6 * len(nodes)
        for n in nodes.values():
            equations -= len(n.get("fixed", []))
        for c in model["constraints"]:
            masters.add(c["master"])
            if c["kind"] == "diaphragm":
                self.assertEqual(len(c["slaves"]), 924)
                equations -= 3 * len(c["slaves"])
                secondary.update(c["slaves"])
            else:
                self.assertEqual(nodes[c["master"]]["xyz"], nodes[c["slave"]]["xyz"])
                self.assertEqual(len(c["dofs"]), 5)
                secondary.add(c["slave"])
                equations -= 5
        self.assertTrue(masters.isdisjoint(secondary))
        self.assertEqual(equations, 101150)
        self.assertAlmostEqual(nodes[data["watch"][-1]]["xyz"][2], 472 * 0.3048)
        for m in members.values():
            a, b = (nodes[key]["xyz"] for key in m["nodes"])
            self.assertGreater(math.dist(a, b), 0.0)
            if a[2] == b[2]:
                # Local y is vertical. Gravity bends each beam about z.
                s = m["section"]
                self.assertEqual(s["y"], [0, 0, 1])
                self.assertGreater(s["iz"], s["iy"])
            else:
                self.assertTrue(m["p_delta"])
        mass = 185 * 135 * 166 * 4.4482216152605 / 9.80665
        self.assertTrue(
            math.isclose(-math.fsum(p[2] for p in data["gravity"].values()), 35 * mass * 9.80665)
        )
        for f, master in enumerate(data["watch"][:-1], 1):
            m = nodes[master]["mass"]
            self.assertTrue(math.isclose(m[0], mass) and m[0] == m[1])
            self.assertTrue(math.isclose(m[5], mass * (185**2 + 135**2) * 0.3048**2 / 12))
            self.assertEqual(len(data["story_cuts"][f"story-{f}"]), 35)

    def test_archive_binds_synthetic_pulse_to_model(self):
        path = ROOT / "tests/reference/seismic/tower-three.json.gz"
        ref = json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(fixture(), (ref["model"], ref["case"]))
        self.assertEqual(len(ref["response"]["springs"]), 48)

    def test_peak_starts_from_rest_and_preserves_both_components(self):
        xy = [[0, 0]] + [[i, -i] for i in range(1, 75)]
        xy[43] = [100, 100]
        d = tower.deck({}, {"12011": xy}, "12011")
        tower.peak_window(d)
        self.assertEqual(d["cases"][0]["input"]["ground_xy_m_s2"], [[0, 0]] + xy[19:67])
        self.assertEqual(len(xy), 75)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tower.peak_window(tower.deck({}, {"12011": xy}, "12011", steps=43))

    def test_replay_elastic_plastic_reversal_and_corruption(self):
        model = {"springs": [{"id": "h", "k": 10, "yield_moment": 1, "b": 0.2}]}
        hinge = {
            "rotation_rad": [0, 0.2, -0.2],
            "moment_nm": [0, 1.2, -1.2],
            "dissipated_j": [0, 0.08, 0.24],
            "first_yield_s": 1,
        }
        h = {"time_s": [0, 1, 2], "springs": {"h": hinge}}
        errors = {}
        tower_audit.check_hinges(model, h, errors)
        self.assertLess(max(errors.values()), 1e-14)
        hinge["moment_nm"][2] = 1.2
        tower_audit.check_hinges(model, h, errors)
        self.assertGreater(errors["moment_nm"], 2)
        hinge["first_yield_s"] = 2
        with self.assertRaisesRegex(ValueError, "first yield"):
            tower_audit.check_hinges(model, h, errors)

    def test_floor_audit_rejects_wrong_acceleration_and_cut_sign(self):
        # Equilibrated mass with motionless floors, mass damping and no twist.
        data = {
            "watch": ["roof", "corner"],
            "rayleigh": [0.02, 0.01],
            "dt_s": 0.01,
            "ground_xy_m_s2": [[0, 0], [0.4, 0]],
        }
        mass = tower.WIDTH * tower.DEPTH * tower.PRESSURE / tower.G
        shear = -mass * 0.4 / (1 + 2 * 0.01 / 0.01)
        h = {
            "joints": {"roof": {"u": [[0] * 6] * 2, "absolute_xy_m_s2": [[0, 0], [0.4, 0]]}},
            "story_shears": {"story-1": {"xy_n": [[0, 0], [shear, 0]]}},
            "drifts": [{"xy": [[0, 0], [0, 0]]}],
            "energy": [{"kinetic_j": 0, "balance_j": 0}] * 2,
            "time_s": [0, 0.01],
            "springs": {
                "h": {
                    "rotation_rad": [0, 0],
                    "moment_nm": [0, 0],
                    "dissipated_j": [0, 0],
                    "first_yield_s": None,
                }
            },
        }
        model = {"springs": [{"id": "h", "k": 100, "yield_moment": 10, "b": 0}]}

        def verify():
            tower_audit.validate(tower_audit.audit(model, data, h), abs(shear))

        verify()
        h["story_shears"]["story-1"]["xy_n"][1][0] *= -1
        with self.assertRaisesRegex(ValueError, "cut_balance"):
            verify()
        h["joints"]["roof"]["absolute_xy_m_s2"][1][0] = 0.5
        with self.assertRaisesRegex(ValueError, "translation"):
            verify()


class Records(unittest.TestCase):
    def test_grid_and_source_pair_checks(self):
        key = "12011"
        _, a, b, _, dt = events.PAIRS[key]

        class Source:
            def read(self, path):
                vals = b"1 -1" if "009" in path or "120111" in path else b"2 -2"
                if path.endswith(".AT2"):
                    return b"a\nb\nUNITS OF G\n2 0.01\n" + vals
                return vals

        with patch.dict(events.PAIRS, {key: ("event", a, b, 2, dt)}):
            rows = events.extract(Source(), Source(), key)
            self.assertEqual(rows, [[0, 0], [9.80665, 19.6133], [-9.80665, -19.6133]])
            wrong = Source()
            wrong.read = lambda _: b"1 -1"
            with self.assertRaisesRegex(ValueError, "different"):
                events.extract(Source(), wrong, key)

    def test_refinement_retains_original_samples_and_duration(self):
        self.assertEqual(len({v[0] for v in events.PAIRS.values()}), 11)
        xy = [[0.0, 0.0], [1.0, -2.0], [-2.0, 2.0]]
        raw = {k: xy for k in events.PAIRS}
        _, batch = events.inputs(raw)
        _, native = events.inputs(raw, native=True)
        for case, control in zip(batch["cases"], native["cases"], strict=True):
            v = case["input"]
            step = control["input"]["dt_s"]
            self.assertEqual(control["input"]["ground_xy_m_s2"], xy)
            if step == 0.02:
                self.assertEqual(v["ground_xy_m_s2"][::2], xy)
                self.assertEqual(v["ground_xy_m_s2"][1::2], [[0.5, -1.0], [-0.5, 0.0]])
            else:
                self.assertEqual(v["ground_xy_m_s2"], xy)
            self.assertEqual((len(v["ground_xy_m_s2"]) - 1) * v["dt_s"], 2 * step)


class PublishedTower(unittest.TestCase):
    def test_tower_window_uses_both_components_and_a_new_start(self):
        xy = [[i, -i] for i in range(3000)]
        suite = {"cases": [{"input": {"dt_s": 0.01, "ground_xy_m_s2": xy}}]}
        data = profiles.segment(suite)["cases"][0]["input"]
        self.assertEqual(data["ground_xy_m_s2"], [[0, 0]] + xy[431:631])
        self.assertNotIn("profile", suite["cases"][0]["input"])

    def setUp(self):
        import tower_results

        self.results = tower_results
        self.report = json.loads(tower_results.RESULT.read_bytes())

    def test_audits_and_chart_match_the_generated_model(self):
        import hashlib

        from parallel import fingerprint

        self.results.verify(self.report)
        model, _ = tower.generate()
        self.assertEqual(
            hashlib.sha256(json.dumps(model).encode()).hexdigest(),
            self.report["giant"]["model_sha256"],
        )
        self.assertEqual(fingerprint(model), self.report["modes"][-1]["model_hash"])
        self.assertEqual(
            self.results.CHART.read_text(), self.results.chart(self.report["giant"]["response"])
        )
        self.assertNotIn("opensees", self.report["giant"])
        self.assertNotIn("comparison", self.report["giant"]["cpu"])
        self.assertEqual(self.report["giant"]["response"]["yielded"], 560)
        self.assertGreater(self.report["peak"]["response"]["yielded"], 0)

    def test_profile_rejects_missing_device_work_and_changed_builds(self):
        import copy

        current = json.loads(hinge_benchmark.ARCHIVE.read_bytes())
        old = json.loads(profiles.ARCHIVE.read_bytes())
        data = json.loads(profiles.RESULT.read_bytes())
        profiles.verify(data, old, current)
        for field, value in [
            ("device_evaluations", 0),
            ("resident_loads", 0),
            ("upload_bytes", -1),
            ("binary_sha256", "wrong"),
            ("wall_s", 0),
            ("response_sha256", "changed"),
            ("suite_sha256", "wrong"),
        ]:
            broken = copy.deepcopy(data)
            broken["after"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                profiles.verify(broken, old, current)

        # A deterministic change in all three runs is still a regression.
        for row in data["after"]:
            row["response_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "changed numerical output"):
            profiles.verify(data, old, current)

    def test_paired_profile_rejects_corrupted_counts_or_comparisons(self):
        import copy

        runs = json.loads(cyclic_tower.RESULT.read_bytes())
        data = json.loads(hinge_benchmark.RESULT.read_bytes())
        old = json.loads(hinge_benchmark.ARCHIVE.read_bytes())
        args = (old["binary_sha256"], self.report["binary_sha256"], runs)
        hinge_benchmark.verify(data, *args)
        for field, value in [
            ("hinge_factorizations", 0),
            ("reduced_rows_total", 0),
            ("reduced_rows_max", 1024),
            ("resident_loads", 0),
            ("binary_sha256", "wrong"),
            ("corrections", 0),
            ("response_sha256", "different"),
        ]:
            bad = copy.deepcopy(data)
            bad["after"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                hinge_benchmark.verify(bad, *args)

        for key, value in (
            ("normalized_error", 0.001),
            ("max_state_difference", {"dissipated_j": 1.0}),
        ):
            bad = copy.deepcopy(data)
            bad["after"][0]["comparison"][key] = value
            with self.assertRaises(ValueError):
                hinge_benchmark.verify(bad, *args)

    def test_compare_state_checks_interior_samples_and_yield_time(self):
        row = {
            "first_yield_s": 0.01,
            "dissipated_j": [0.0, 1.0, 2.0],
            "cumulative_plastic_rad": [0.0, 0.01, 0.02],
        }
        for key, value in (
            ("first_yield_s", None),
            ("dissipated_j", [0.0, 0.99, 2.0]),
            ("cumulative_plastic_rad", [0.0, math.nan, 0.02]),
            ("dissipated_j", [0.0, 2.0]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                profiles.compare_state({"h": row}, {"h": {**row, key: value}}, 3)

    def test_refuse_incomplete_or_mislabelled_evidence(self):
        import copy

        for keys, value in [
            (("peak", "cuda", "comparison", "reference"), "CPU"),
            (("giant", "cpu", "audit", "moment_nm"), 0.1),
            (("giant", "cuda", "model_sha256"), "unrelated"),
            (("queue", "queued", "cases", 0, "response_sha256"), "different"),
            (("frame", "events", 0, "steps"), 2),
            (("cape_5ms", "opensees", "timing", "steps"), 3600),
            (("peak", "opensees", "wall_s"), -1),
        ]:
            bad = copy.deepcopy(self.report)
            current = bad
            for key in keys[:-1]:
                current = current[key]
            current[keys[-1]] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                self.results.readme(bad)
