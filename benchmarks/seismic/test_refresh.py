"""Guard README publication and replay without a GPU or an OpenSees installation."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import refresh
import tower_results
import trend


class Publication(unittest.TestCase):
    def setUp(self):
        self.report = refresh.read(refresh.SNAPSHOT)

    def test_readme_agrees_with_checked_snapshot(self):
        text = refresh.README.read_text()
        self.assertEqual(refresh.replace_block(text, refresh.render(self.report)), text)
        self.assertEqual(
            trend.CHART.read_text(), trend.render(refresh.read(trend.HISTORY), self.report)
        )

        for path, svg in trend.parallel_charts(refresh.read(trend.HISTORY), self.report).items():
            self.assertEqual(path.read_text(), svg)

    def test_write_only_replaces_the_marked_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            readme = Path(tmp) / "README.md"
            readme.write_text(f"before\n{refresh.START}stale{refresh.END}\nafter\n")
            chart = Path(tmp) / "chart.svg"
            chart.write_text(trend.CHART.read_text())
            with (
                patch.object(refresh, "README", readme),
                patch.object(trend, "CHART", chart),
                patch.object(tower_results, "CHART", Path(tmp) / "tower.svg"),
                patch.object(trend, "PARALLEL", Path(tmp) / "history.svg"),
                patch.object(trend, "SCALE", Path(tmp) / "size.svg"),
                patch.object(refresh, "source_digest", return_value=self.report["source_sha256"]),
                patch.object(sys, "argv", ["refresh.py"]),
            ):
                tower_results.CHART.write_text(
                    refresh.RESULTS.joinpath("tower-drift.svg").read_text()
                )
                trend.PARALLEL.write_text(
                    refresh.RESULTS.joinpath("parallel-history.svg").read_text()
                )
                trend.SCALE.write_text(refresh.RESULTS.joinpath("frame-scaling.svg").read_text())
                self.assertRaisesRegex(ValueError, "stale", refresh.main)
                sys.argv.append("--write")
                refresh.main()
                self.assertEqual(
                    readme.read_text(), f"before\n{refresh.render(self.report)}\nafter\n"
                )
                sys.argv.pop()
                for path in (chart, trend.PARALLEL, trend.SCALE, tower_results.CHART):
                    content = path.read_text()
                    path.write_text("stale")
                    self.assertRaisesRegex(ValueError, "stale earthquake chart", refresh.main)
                    path.write_text(content)
                with patch.object(refresh, "source_digest", return_value="changed"):
                    self.assertRaisesRegex(ValueError, "solver changed", refresh.main)

    def test_malformed_markers(self):
        for text in ("", refresh.END + refresh.START, refresh.START * 2 + refresh.END):
            self.assertRaisesRegex(ValueError, "markers", refresh.replace_block, text, "new")

    def test_incomplete_or_faster_by_omission(self):
        entry = self.report["cases"]["wide"]["current_cuda"]
        entry["process_s"].pop()
        entry["checked_s"].pop()
        self.assertRaisesRegex(ValueError, "unequal", refresh.render, self.report)
        del self.report["cases"]["wide"]
        self.assertRaisesRegex(ValueError, "incomplete", refresh.render, self.report)

    def test_invalid_wall_times(self):
        entry = self.report["cases"]["single-long"]["baseline_cpu"]
        for bad in [0, -1, float("nan"), float("inf"), entry["checked_s"][0] + 1]:
            entry["process_s"][0] = bad
            self.assertRaisesRegex(ValueError, "invalid timing", refresh.render, self.report)

    def test_wrong_histories_or_worker_count(self):
        cases = self.report["cases"]
        for item, field, invalid in [
            (cases["single-long"], "model_sha256", "wrong"),
            (cases["recorded"]["current_cpu"], "response_sha256", "wrong"),
            (cases["long"], "cuda_response_sha256", []),
            (cases["wide"], "workers", 1),
            (cases["wide"], "cpu_response_sha256", []),
        ]:
            with patch.dict(item, {field: invalid}):
                self.assertRaisesRegex(
                    ValueError, "changed|unexpected", refresh.render, self.report
                )

    def test_older_response_hash_cannot_replace_reverified_current_wide_history(self):
        old = refresh.read(refresh.RESULTS / "pivots-suites.json")["wide"]["fair"]
        for backend in ("cpu", "cuda"):
            hashes = old["current_" + backend]["response_sha256"]
            with patch.dict(self.report["cases"]["wide"], {backend + "_response_sha256": hashes}):
                self.assertRaisesRegex(
                    ValueError, "unexpected suite response", refresh.render, self.report
                )

    def test_collect_rejects_source_drift_before_reading_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "source.sha256").write_text("different")
            self.assertRaisesRegex(
                ValueError, "solver changed", refresh.collect, root, "host", root
            )
