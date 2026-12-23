"""Verify that the published graph tracks comparable unprofiled measurements."""

import copy
import unittest
import xml.etree.ElementTree as ET

import trend
from refresh import RESULTS, SNAPSHOT, read
from suite_profile import digest


class Trend(unittest.TestCase):
    def setUp(self):
        self.history = read(trend.HISTORY)
        self.report = read(SNAPSHOT)

    def test_legacy_points_use_original_modified_newton_trials(self):
        for i, name in enumerate(["corrections", "corrections", "forces", "pivots"]):
            point = self.history[i]
            path = RESULTS / f"{name}-recorded-frame.json"
            data = read(path)
            self.assertEqual(point["experiment_sha256"], digest(path))
            self.assertEqual(point["model_sha256"], data["model_sha256"])
            self.assertEqual(
                point["reference_sha256"],
                data.get("archive_response_sha256", data.get("reference_sha256")),
            )
            prefix = "baseline_" if not i else ""
            self.assertEqual(
                point["binary_sha256"], data["baseline_sha256" if not i else "binary_sha256"]
            )
            for backend, method in [("cpu_s", point["cpu_solver"]), ("cuda_s", "cuda_sparse")]:
                if "runs" in data:
                    times = [
                        r["solver_wall_s"] for r in data["runs"] if r["solver"] == prefix + method
                    ]
                else:
                    (times,) = [
                        r["wall_s"]
                        for r in data["fast_fea"]
                        if r["solver"] == method and r["newton"] == "modified"
                    ]
                self.assertEqual(point[backend], times)

    def test_repeat_replaces_last_build_and_new_build_appends(self):
        repeat = trend.update(self.history, self.report)
        self.assertEqual(repeat, self.history)
        self.report.update(binary_sha256="e" * 64, label="A & B")
        new = trend.update(repeat, self.report)
        self.assertEqual(new[:-1], self.history)
        svg = ET.fromstring(trend.render(new, self.report))
        self.assertIn("A & B", "".join(svg.itertext()))
        self.assertEqual(len(svg.findall(".//{*}polyline")), 2)

    def test_long_history_limits_labels_but_plots_every_build(self):
        for n in (1, 8, 41):
            points = [dict(self.history[-1], label=f"Build {i}") for i in range(n)]
            self.report["label"] = points[-1]["label"]
            svg = ET.fromstring(trend.render(points, self.report))
            labels = [e.text for e in svg.findall(".//{*}text") if e.text.startswith("Build ")]
            self.assertLessEqual(len(labels), 7)
            self.assertEqual(labels[0], "Build 0")
            self.assertEqual(labels[-1], self.report["label"])
            lines = svg.findall(".//{*}polyline")
            self.assertEqual([len(line.get("points").split()) for line in lines], [n, n])

    def test_different_hosts_do_not_share_a_line(self):
        self.report.update(machine="separate host", label="New host")
        new = trend.update(self.history, self.report)
        svg = trend.render(new, self.report)
        self.assertIn("New host", svg)
        self.assertNotIn("Baseline", svg)

    def test_changed_inputs_invalid_times_and_stale_point(self):
        for field, value in [
            ("model_sha256", "other"),
            ("reference_sha256", "other"),
            ("cpu_s", [1, 2]),
            ("cuda_s", [1, 2, float("nan")]),
            ("date", "2100-01-01"),
            ("label", "Too long for the graph"),
            ("label", " spaces "),
        ]:
            changed = [copy.deepcopy(self.history[-1]), self.history[-1]]
            changed[0][field] = value
            self.assertRaises(ValueError, trend.render, changed, self.report)
        self.report["cases"][trend.CASE]["current_cuda"]["process_s"][0] += 1
        self.assertRaisesRegex(
            ValueError, "current snapshot", trend.render, self.history, self.report
        )
