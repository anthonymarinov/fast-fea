"""Exercise process timing and replay checks without an OpenSees installation."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import opensees_compare as single
import opensees_suite as batch
from suite_profile import digest


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.case = {
            "kind": "history",
            "id": "pulse",
            "input": {
                "newton": "modified",
                "linear_solver": "sparse",
                "profile": False,
                "equilibrium_rtol": 1e-12,
                "dt_s": 0.01,
                "ground_xy_m_s2": [[0, 0], [0, 0]],
            },
        }
        self.target = {
            "joints": {},
            "springs": {},
            "drifts": [],
            "story_shears": {"base": [[0, 0], [20, -1]]},
        }
        ledger = dict.fromkeys(
            ("input_j", "balance_j", "internal_work_j", "damping_j", "kinetic_j"), 0.0
        )
        self.record = {
            "history": {
                **self.target,
                "time_s": [0.0, 0.01],
                "energy": [ledger, ledger],
                "story_shears": {
                    "base": {"xy_n": copy.deepcopy(self.target["story_shears"]["base"])}
                },
            },
            "linear_solver": "cuda_sparse",
            "newton": "modified",
            "profile": None,
            "gpu": {},
            "accepted": [{"dt_s": 0.01, "time_s": 0.01, "corrections": 2, "residual_inf": 0.0}],
            "steps": 1,
            "cutbacks": [],
            "dynamic_factorizations": 1,
        }
        self.model = root / "model.json"
        single.save(self.model, {})
        self.suite = root / "run-0-cuda_sparse.json"
        self.exp = {
            "model_sha256": digest(self.model),
            "newton": "modified",
            "binary_sha256": "bin",
            "equations": 1,
            "reference_sha256": "ref",
            "runs": [],
        }
        for solver in ["condensed", "cuda_sparse"]:
            case = copy.deepcopy(self.case)
            case["input"]["linear_solver"] = solver.removeprefix("cuda_")
            path = root / f"run-0-{solver}"
            path.mkdir()
            single.save(path.with_suffix(".json"), {"cases": [case]})
            file = path / "case-0000.json"
            single.save(file, {**self.record, "linear_solver": solver})
            self.exp["runs"].append(
                {
                    "solver": solver,
                    "factors": 1,
                    "solver_wall_s": 2.0,
                    "checked_wall_s": 4.0,
                    "suite_sha256": digest(path.with_suffix(".json")),
                    "case_file_sha256": digest(file),
                }
            )
        single.save(root / "results.json", self.exp)
        self.ops = root / "reference"
        self.write_response(self.ops, "pulse")
        single.record_trial(self.model, self.suite, "Newton", self.ops, 10.0)

    def write_response(self, folder, name):
        folder.mkdir()
        single.save(
            folder / "case-0000.json",
            {
                "id": name,
                "response": self.target,
                "opensees": "test",
                "system": "UmfPack",
                "algorithm": "Newton",
                "max_iterations": 30,
                "timing": {
                    "model_s": 1.0,
                    "history_s": 8.0,
                    "gravity_analyze_s": 1.0,
                    "dynamic_analyze_s": 6.0,
                    "steps": 1,
                    "dynamic_iterations": 2,
                },
            },
        )

    def replay(self):
        return single.compare([self.root], [self.ops])

    def test_uses_only_complete_process_time(self):
        for r in self.replay()["fast_fea"]:
            self.assertEqual(r["opensees_over_fast_fea"], {"Newton": 5.0})
        path = self.ops / "timing.json"
        single.save(path, {**single.read(path), "wall_s": 7.0})
        self.assertRaisesRegex(ValueError, "invalid OpenSees timing", self.replay)

    def test_elastic_control_without_lu_trials(self):
        label = "elastic_condensed"
        trial = self.exp["runs"][0]
        old = self.root / "run-0-condensed"
        folder = self.root / f"run-0-{label}"
        old.rename(folder)
        case = copy.deepcopy(self.case)
        case["input"]["linear_solver"] = label
        deck = folder.with_suffix(".json")
        single.save(deck, {"cases": [case]})
        output = folder / "case-0000.json"
        single.save(output, {**self.record, "linear_solver": label})
        trial.update(solver=label, suite_sha256=digest(deck), case_file_sha256=digest(output))
        single.save(self.root / "results.json", {**self.exp, "cpu_control": label})
        self.assertEqual([r["solver"] for r in self.replay()["fast_fea"]], [label, "cuda_sparse"])
        single.save(self.root / "results.json", {**self.exp, "cpu_control": "other"})
        self.assertRaisesRegex(ValueError, "unknown CPU control", self.replay)

    def test_fast_host_cpu_time_includes_all_child_threads(self):
        self.exp["affinity"] = [0, 1]
        for run in self.exp["runs"]:
            run["host_cpu_s"] = 2.5
        single.save(self.root / "results.json", self.exp)
        for trial in self.replay()["fast_fea"]:
            self.assertEqual(trial["affinity"], [0, 1])
            self.assertEqual(trial["mean_cpu_cores"], [1.25])
        self.exp["runs"][0]["host_cpu_s"] = -1
        single.save(self.root / "results.json", self.exp)
        self.assertRaisesRegex(ValueError, "invalid Fast-FEA CPU time", self.replay)

    def test_thread_setting_is_distinct_from_observed_core_use(self):
        path = self.ops / "case-0000.json"
        record = single.read(path)
        record.update(system="SuperLU", numberer="Plain", threads=8)
        record["timing"]["history_cpu_s"] = 12.0
        single.save(path, record)
        single.record_trial(self.model, self.suite, "Newton", self.ops, 10.0)
        trial = self.replay()["opensees"][0]
        self.assertEqual(trial["threads"], 8)
        self.assertEqual(trial["mean_cpu_cores"], 1.5)
        other = self.root / "other"
        other.mkdir()
        for change in ({"threads": 1}, {"system": "UmfPack"}, {"numberer": "RCM"}):
            single.save(other / "case-0000.json", {**record, **change})
            single.record_trial(self.model, self.suite, "Newton", other, 10.0)
            self.assertRaisesRegex(
                ValueError, "mixed OpenSees", single.compare, [self.root], [self.ops, other]
            )

    def test_child_sets_thread_limits_before_loading_opensees(self):
        with patch.object(single.subprocess, "run") as start:
            single.launch(self.model, self.suite, "Newton", self.ops, 30, threads=8)
        args = start.call_args.args[0]
        self.assertEqual(args[args.index("--threads") + 1], "8")
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            self.assertEqual(start.call_args.kwargs["env"][key], "8")

    def test_changed_files_and_duplicate_trials(self):
        self.assertRaisesRegex(ValueError, "duplicate", single.compare, [self.root], [self.ops] * 2)
        for path in [
            self.suite,
            self.model,
            self.ops / "case-0000.json",
            self.root / "run-0-condensed/case-0000.json",
        ]:
            saved = path.read_bytes()
            path.write_bytes(saved + b" ")
            self.assertRaisesRegex(ValueError, "mismatch|changed", self.replay)
            path.write_bytes(saved)

    def test_changed_motion_or_grid_cannot_hide_behind_new_file_hashes(self):
        path = self.root / "run-0-condensed.json"
        deck = single.read(path)
        deck["cases"][0]["input"]["dt_s"] /= 2
        single.save(path, deck)
        self.exp["runs"][0]["suite_sha256"] = digest(path)
        single.save(self.root / "results.json", self.exp)
        self.assertRaisesRegex(ValueError, "different Fast-FEA input", self.replay)

    def test_rejects_incomplete_or_mislabelled_opensees_trials(self):
        path = self.ops / "case-0000.json"
        original = single.read(path)
        for updates in (
            {"id": "wrong"},
            {"system": "wrong"},
            {"numberer": "bad", "threads": 1},
            {
                "threads": 0,
                "numberer": "RCM",
                "timing": {**original["timing"], "history_cpu_s": 8.0},
            },
            {
                "threads": 8,
                "numberer": "RCM",
                "timing": {**original["timing"], "history_cpu_s": -1.0},
            },
            {"algorithm": "ModifiedNewton"},
            {"timing": {**original["timing"], "steps": 2}},
        ):
            single.save(path, {**original, **updates})
            single.record_trial(self.model, self.suite, "Newton", self.ops, 10.0)
            self.assertRaisesRegex(ValueError, "OpenSees", self.replay)

    def test_signed_response_required_even_with_matching_digests(self):
        self.target["story_shears"]["base"][1][1] *= -1
        path = self.ops / "case-0000.json"
        single.save(path, {**single.read(path), "response": self.target})
        single.record_trial(self.model, self.suite, "Newton", self.ops, 10.0)
        self.assertRaisesRegex(ValueError, "absolute error", self.replay)

    def test_suite_compares_all_workers_and_times_the_group(self):
        cases = [self.case, {**self.case, "id": "second"}]
        deck = self.root / "cuda-suite.json"
        single.save(deck, {"cases": cases})
        runs = []
        for prefix, build in [("", "current"), ("baseline-", "baseline")]:
            folder = self.root / f"{prefix}run-0-cuda-2"
            folder.mkdir()
            records = []
            hashes = []
            for i, case in enumerate(cases):
                path = folder / f"case-{i:04d}.json"
                single.save(path, self.record)
                records.append({"id": case["id"], "file": path.name, "status": "ok"})
                hashes.append(digest(path))
            single.save(
                folder / "manifest.json",
                {"failed": 0, "backend": "cuda", "workers": 2, "cases": records},
            )
            runs.append(
                {
                    "build": build,
                    "backend": "cuda",
                    "workers": 2,
                    "solver_wall_s": 2.0,
                    "checked_wall_s": 3.0,
                    "case_file_sha256": hashes,
                }
            )
        single.save(
            self.root / "results.json",
            {**self.exp, "cuda_suite_sha256": digest(deck), "motions": 2, "runs": runs},
        )

        def launch(_model, suite, _algorithm, folder, _limit, *, threads):
            self.assertEqual(threads, 1)
            self.write_response(folder, single.read(suite)["cases"][0]["id"])
            path = folder / "case-0000.json"
            r = single.read(path)
            r["timing"]["history_cpu_s"] = 7.9
            single.save(path, {**r, "threads": threads, "numberer": "RCM"})
            return 10.0

        with (
            patch.object(batch, "launch", launch),
            patch.object(batch.time, "perf_counter", side_effect=[20.0, 32.0]),
        ):
            report = batch.compare(self.root, self.root / "out", 2)
        self.assertEqual(report["opensees_over_fast_fea"], 6.0)
        self.assertEqual([r["id"] for r in report["opensees"]], ["pulse", "second"])
        self.assertEqual(report["worst"]["normalized_error"], 0.0)
