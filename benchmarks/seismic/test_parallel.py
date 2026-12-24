"""Keep the graph comparison tied to the same inputs, solver builds and signed outputs."""

import copy
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import parallel
import trend
from refresh import SNAPSHOT, read
from scale import recorded_frame


class Parallel(unittest.TestCase):
    def setUp(self):
        self.controls = read(parallel.CONTROLS)
        self.report = read(SNAPSHOT)
        self.batch = self.report["parallel"]
        self.history = read(trend.HISTORY)

    def test_four_exact_copies_and_four_distinct_pulses(self):
        model, deck = recorded_frame(12, 6)
        other, batch = parallel.inputs(parallel.RIDGE)
        self.assertEqual(other, model)
        expected = deck["cases"][0]["input"]
        expected.update(
            profile=False, linear_solver="sparse", newton="modified", equilibrium_rtol=1e-12
        )
        self.assertEqual([c["input"] for c in batch["cases"]], [expected] * 4)
        self.assertEqual(len({c["id"] for c in batch["cases"]}), 4)
        motions = None
        for key in parallel.SIZES:
            _, deck = parallel.inputs(key)
            current = [c["input"]["ground_xy_m_s2"] for c in deck["cases"]]
            self.assertEqual(len({parallel.fingerprint(x) for x in current}), 4)
            self.assertEqual([len(x) for x in current], [91] * 4)
            self.assertTrue(all(c["input"]["dt_s"] == 0.02 for c in deck["cases"]))
            if motions is not None:
                self.assertEqual(current, motions)
            motions = current

    def test_actual_parallelism_and_identical_reference_results(self):
        parallel.validate_report(self.report, self.controls)
        for group in self.controls.values():
            self.assertGreater(group["cores"], 3.5)
        repeats = read(parallel.REPEATS)
        medians = parallel.size_medians(self.controls, repeats)
        self.assertEqual(len(medians), 5)
        with patch.dict(repeats, {"3": [repeats["3"][0]] * 2}):
            self.assertRaisesRegex(
                ValueError, "repeated OpenSees", parallel.size_medians, self.controls, repeats
            )
        repeats["3"][1]["trials"][2]["response_sha256"] = "wrong"
        self.assertRaisesRegex(
            ValueError, "different OpenSees", parallel.size_medians, self.controls, repeats
        )
        repeats["3"].pop()
        self.assertRaisesRegex(
            ValueError, "three process", parallel.size_medians, self.controls, repeats
        )

    def test_wrong_work_or_method_cannot_be_published(self):
        case = self.batch["cases"]["3"]
        group = self.controls["3"]
        job = group["trials"][0]
        for obj, key, value in [
            (self.batch, "binary_sha256", "other"),
            (case, "workers", 1),
            (case, "affinity", [4, 5, 6, 7]),
            (case, "equations", 463),
            (case["cpu"], "response_sha256", ["0" * 64] * 4),
            (case["cuda"], "process_s", [1, 2]),
            (case["cuda"], "process_s", [1, 2, float("nan")]),
            (case["cpu"], "input_sha256", "wrong"),
            (case["cpu"], "max_normalized_error", 0.1),
            (group, "wall_s", job["wall_s"] / 2),
            (group, "cores", 1),
            (job, "threads", 4),
            (job, "algorithm", "ModifiedNewton"),
            (job, "suite_sha256", "wrong"),
            (job["timing"], "steps", 89),
            (job["timing"], "history_cpu_s", 0),
        ]:
            with self.subTest(key=key), patch.dict(obj, {key: value}):
                self.assertRaises(ValueError, parallel.validate_report, self.report, self.controls)
        del self.batch["cases"]["48"]
        self.assertRaisesRegex(
            ValueError, "incomplete", parallel.validate_report, self.report, self.controls
        )

    def test_fixed_ridgecrest_control_and_three_size_series(self):
        charts = trend.parallel_charts(self.history, self.report)
        for path, count, n in [(trend.PARALLEL, 2, len(self.history)), (trend.SCALE, 3, 5)]:
            svg = ET.fromstring(charts[path])
            self.assertIn("OpenSees CPU", "".join(svg.itertext()))
            self.assertIn("log scale", "".join(svg.itertext()))
            lines = svg.findall(".//{*}polyline")
            self.assertEqual([len(line.get("points").split()) for line in lines], [n] * count)
        self.assertIn("fixed reference", charts[trend.PARALLEL])
        self.assertNotIn("fixed reference", charts[trend.SCALE])
        past = copy.deepcopy(self.history)
        past[0]["parallel"]["cuda"]["response_sha256"][2] = "f" * 64
        self.assertRaisesRegex(ValueError, "diverged", trend.parallel_charts, past, self.report)
        self.report.update(machine="Other workstation", label="New host")
        new = trend.update(self.history, self.report)
        for chart in trend.parallel_charts(new, self.report).values():
            self.assertNotIn("OpenSees", chart)
            self.assertNotIn("Baseline", chart)
