"""Audit the same station motions, solver settings and signed-response checks."""

import hashlib
import json
import unittest
from collections import Counter

import recovery
import stations
from measure import HERE
from opensees_compare import read


class InitialStress(unittest.TestCase):
    def setUp(self):
        self.results = HERE / "results"
        self.experiment = read(self.results / "initial-stress.json")

    def test_rotated_runs_against_the_three_station_control(self):
        study = self.experiment
        prior = read(self.results / "rows-stations.json")
        self.assertEqual(study["builds"]["baseline"], prior["binary_sha256"])
        self.assertNotEqual(study["builds"]["current"], study["builds"]["baseline"])
        for field in ("model_sha256", "reference_sha256"):
            self.assertEqual(study[field], prior[field])
        _, suite = stations.generate()
        digests = {}
        for method in ("modified", "initial_stress"):
            for case in suite["cases"]:
                case["input"].update(newton=method, equilibrium_rtol=1e-12, linear_solver="sparse")
            digests[method] = hashlib.sha256(json.dumps(suite).encode()).hexdigest()
        self.assertEqual(digests["modified"], prior["suite_sha256"])
        groups = Counter()
        for run in study["runs"]:
            backend = run["backend"]
            groups[run["build"], backend, run["newton"]] += 1
            self.assertEqual(run["workers"], 3)
            self.assertEqual(run["solver"], "sparse" if backend == "cpu" else "cuda_sparse")
            self.assertEqual(len(run["case_file_sha256"]), 3)
            self.assertEqual(run["suite_sha256"], digests[run["newton"]])
            self.assertTrue(0 < run["solver_wall_s"] <= run["checked_wall_s"])
            self.assertLess(run["worst"]["normalized_error"], 1.68e-11)
            self.assertEqual(list(run["stations"]), prior["stations"])
            for site in run["stations"].values():
                self.assertEqual((site["yielded"], site["cutbacks"]), (96, 0))
                self.assertGreater(site["corrections"], 2201)
                if backend == "cuda":
                    self.assertEqual(site["update_rows"], 240)
                    self.assertLessEqual(site["reduced_rows_max"], site["update_rows"])
                    self.assertLessEqual(site["reduced_factorizations"], site["reduced_rows_total"])
        self.assertEqual(groups.pop(("baseline", "cuda", "modified")), 5)
        self.assertEqual(groups, {("current", b, m): 5 for b in ("cpu", "cuda") for m in digests})

    def test_refinement_matches_opensees_on_each_grid(self):
        data = read(self.results / "initial-stress-refinement.json")
        ref = read(self.results / "rows-refinement.json")
        self.assertEqual(data["binary_sha256"], self.experiment["builds"]["current"])
        self.assertEqual(len(data["runs"]), 8)
        for run, old in zip(data["runs"], ref["runs"], strict=True):
            for key in ("backend", "linear_solver", "subdivisions", "step_s", "reference_sha256"):
                self.assertEqual(run[key], old[key])
            self.assertEqual(run["newton"], "initial_stress")
            self.assertEqual(run["accepted"], 2201 * run["subdivisions"])
            self.assertEqual(run["hinges_yielded"], 16)
            self.assertLess(run["worst"]["normalized_error"], 4.8e-11)
            self.assertLess(run["max_work_imbalance_j"], 1e-5)

    def test_iteration_limits_and_recovery_match_full_newton(self):
        for backend in ("cpu", "cuda"):
            report = read(self.results / f"initial-stress-recovery-{backend}.json")
            self.assertEqual(report["binary_sha256"], self.experiment["builds"]["current"])
            self.assertEqual(report["backend"], backend)
            methods = report["methods"]
            self.assertEqual(set(methods), {"full", "modified", "initial_stress"})
            for method, data in methods.items():
                inputs = recovery.suite(method, 4)["cases"]
                self.assertEqual(len({c["id"] for c in inputs}), 12)
                self.assertEqual(
                    data["limits_without_cutbacks"],
                    ["0.02-3", "0.02-6", "0.04-3", "0.04-6", "0.12-6"],
                )
                self.assertEqual(data["bisections"], 21)
                self.assertEqual(data["finished_with_cutbacks"], 12)
                self.assertLess(data["max_abs_difference"]["rotation_rad"], 1e-10)
                self.assertLess(data["max_abs_difference"]["moment_nm"], 1e-4)
