"""Pin the recorded signals and check the kinematics without OpenSees or CUDA."""

import hashlib
import json
import unittest

import stations
from cases import DOFS
from measure import HERE


class Stations(unittest.TestCase):
    def test_three_distinct_paired_records_and_full_grid(self):
        _, suite = stations.generate()
        cases = suite["cases"]
        self.assertEqual([c["id"] for c in cases], ["clc", "ccc", "tow2"])
        for c in cases:
            data = c["input"]
            self.assertEqual(data["dt_s"], 0.01)
            self.assertEqual(data["scale_xy"], [1.0, 1.0])
            xy = data["ground_xy_m_s2"]
            self.assertEqual(len(xy), 2202)
            self.assertEqual(xy[0], [0.0, 0.0])
            self.assertEqual(xy[-200:], [[0.0, 0.0]] * 200)
        self.assertEqual(
            hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest(),
            "487eaedec46d6098ac7d5174b40ff5650bd242b6c0f66795262eb6c997d385bc",
        )
        self.assertRaisesRegex(ValueError, "station file", stations.extract, "CCC", b"corrupt")

    def test_all_beam_ends_release_only_the_hinge_rotation(self):
        model, _ = stations.generate()
        joints = {n["id"]: n["xyz"] for n in model["nodes"]}
        constraints = {c["slave"]: c for c in model["constraints"]}
        ends = {end for m in model["members"] if not m.get("p_delta") for end in m["nodes"]}
        self.assertEqual(len(ends), 96)
        self.assertEqual(ends, set(constraints))
        self.assertEqual(len(model["springs"]), 96)
        for spring in model["springs"]:
            a, b = spring["nodes"]
            self.assertNotIn(a, constraints)
            self.assertIn(b, ends)
            self.assertEqual(joints[a], joints[b])
            self.assertEqual(constraints[b]["master"], a)
            self.assertEqual(set(constraints[b]["dofs"]), set(DOFS) - {spring["axis"]})
            ends.remove(b)

    def test_station_trials_match_generated_inputs_and_independent_control(self):
        folder = HERE / "results"
        trials = (folder / "rows-stations.json").read_bytes()
        data = json.loads(trials)
        controls = json.loads((folder / "rows-stations-opensees.json").read_bytes())
        self.assertEqual(len(controls), 3)
        model, suite = stations.generate()
        for c in suite["cases"]:
            c["input"].update(newton="modified", equilibrium_rtol=1e-12, linear_solver="sparse")
        for payload, field in [(model, "model_sha256"), (suite, "suite_sha256")]:
            self.assertEqual(hashlib.sha256(json.dumps(payload).encode()).hexdigest(), data[field])
        self.assertEqual(data["suite_sha256"], data["cuda_suite_sha256"])
        for control in controls:
            self.assertEqual(hashlib.sha256(trials).hexdigest(), control["experiment_sha256"])
            self.assertEqual(data["reference_sha256"], control["opensees_response_sha256"])
            self.assertEqual([r["id"] for r in control["opensees"]], data["stations"])
            self.assertEqual([r["threads"] for r in control["opensees"]], [1, 1, 1])
            for backend, report in [("cuda", control), ("cpu", control["cpu"])]:
                self.assertEqual(report["fast_fea"]["processes"], 6)
                self.assertLess(report["worst"]["normalized_error"], 1.68e-11)
                self.assertEqual(
                    report["fast_fea_wall_s"],
                    [
                        r["solver_wall_s"]
                        for r in data["runs"]
                        if r["build"] == "current" and r["backend"] == backend
                    ],
                )
        for run in data["runs"]:
            self.assertEqual(run["workers"], 3)
            self.assertEqual(list(run["stations"]), data["stations"])
            for station in run["stations"].values():
                self.assertEqual(station["yielded"], 96)
                self.assertEqual(station["cutbacks"], 0)
                if run["backend"] == "cuda":
                    self.assertLessEqual(station["reduced_rows_max"], station["update_rows"])
                    self.assertEqual(station["update_rows"], 240)
