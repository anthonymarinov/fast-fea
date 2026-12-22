"""Enforce work counts and response equality in the suite comparisons."""

import json
import tempfile
import unittest
from pathlib import Path

from suite_profile import admission, digest, response_hash, verify_trials
from throughput import sharing


class OutputIntegrity(unittest.TestCase):
    def test_replay_verifies_exact_files_separately_from_numerical_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [{"id": "pulse", "file": "pulse.json", "status": "ok"}]
            manifest = {"cases": cases, "failed": 0, "backend": "cpu", "workers": 1}
            result = {
                "linear_solver": "condensed",
                "newton": "modified",
                "history": {},
                "accepted": [],
                "steps": 0,
                "cutbacks": [],
                "dynamic_factorizations": 0,
            }
            data = {"runs": []}
            for build, prefix in [("baseline", "baseline-"), ("current", "")]:
                folder = root / f"{prefix}run-0-cpu-1"
                folder.mkdir()
                (folder / "manifest.json").write_text(json.dumps(manifest))
                path = folder / "pulse.json"
                path.write_text(json.dumps({**result, "profile": build}))
                data["runs"].append(
                    {
                        "build": build,
                        "backend": "cpu",
                        "workers": 1,
                        "case_file_sha256": [digest(path)],
                    }
                )

            def verify():
                return verify_trials(root, data, cases, 1, "cpu")

            self.assertEqual(verify()["response_sha256"], [response_hash(result)])
            cases[0]["input"] = {"linear_solver": "elastic_condensed"}
            self.assertRaisesRegex(ValueError, "wrong solver", verify)
            cases[0]["input"]["linear_solver"] = "condensed"
            # Same numerical values, different bytes. Detect even a change
            # that would survive both JSON decoding and the response hash.
            path.write_text(json.dumps(result))
            self.assertRaisesRegex(ValueError, "changed output.*pulse.json", verify)
            del data["runs"][0]["case_file_sha256"]
            self.assertRaisesRegex(ValueError, "missing trial output hashes", verify)
            del data["runs"][1]["case_file_sha256"]
            self.assertEqual(verify()["processes"], 2)
            path.write_bytes(b'{"steps":1\x18}')
            self.assertRaisesRegex(ValueError, "invalid JSON.*pulse.json", verify)


class Admission(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "workers": 3,
            "requested_workers": 8,
            "shared_bytes": 64 << 20,
            "per_worker_bytes": 40 << 20,
            "budget_bytes": 256 << 20,
            "usable_bytes": 200 << 20,
            "free_after_context_bytes": 264 << 20,
            "estimated_bytes": 184 << 20,
        }
        self.manifest = {"workers": 3, "cuda_memory": self.plan}

    def test_account_for_shared_bytes_and_available_memory(self):
        self.assertEqual(admission(self.manifest, 8, 256), 3)
        self.assertEqual(admission({"workers": 8}, 8, None), 8)
        self.assertRaisesRegex(ValueError, "unexpected", admission, self.manifest, 8, None)
        self.assertRaisesRegex(ValueError, "missing", admission, {"workers": 8}, 8, 256)

    def test_reject_wrong_count_or_cost(self):
        for key in self.plan:
            plan = dict(self.plan, **{key: 0})
            with self.subTest(key=key):
                self.assertRaises(
                    ValueError, admission, {"workers": 3, "cuda_memory": plan}, 8, 256
                )
        self.assertRaises(ValueError, admission, self.manifest, 8, 64)
        self.assertRaises(ValueError, admission, self.manifest, 4, 256)


class SharedSetup(unittest.TestCase):
    def setUp(self):
        self.records = []
        for reuse in (False, True):
            self.records.append(
                {
                    "gravity_reused": reuse,
                    "gpu": {
                        "sparse_anchors": 1 if reuse else 2,
                        "block_entries": 14,
                        "plan_cache_hits": int(reuse),
                        "block_upload_bytes": 0 if reuse else 256,
                        "cache_bytes_added": 0 if reuse else 192,
                        "influence_solves": 0 if reuse else 2,
                        "influence_cache_hits": int(reuse),
                        "host_to_device_bytes": 1024,
                        "solves": 64,
                        "factorizations": 40,
                    },
                }
            )

    def test_order_independent_totals(self):
        first = sharing(self.records, "cuda_sparse")
        self.assertEqual(sharing(self.records[::-1], "cuda_sparse"), first)
        self.assertEqual(first["gravity_reuses"], 1)
        self.assertEqual(first["gpu_totals"]["influence_solves"], 2)
        self.assertEqual(first["gpu_totals"]["host_to_device_bytes"], 2048)

    def test_elastic_cpu_gravity_must_be_shared(self):
        self.assertEqual(sharing(self.records, "elastic_condensed")["gravity_reuses"], 1)
        self.records[1]["gravity_reused"] = False
        self.assertRaisesRegex(
            ValueError, "gravity reuse", sharing, self.records, "elastic_condensed"
        )

    def test_legacy_counts(self):
        for i, r in enumerate(self.records):
            del r["gravity_reused"]
            g = r["gpu"]
            for key in ("influence_cache_hits", "block_upload_bytes", "cache_bytes_added"):
                del g[key]
            g.update(sparse_anchors=2, influence_solves=2, plan_cache_hits=2 * i)
        result = sharing(self.records, "cuda_sparse")
        self.assertEqual(result["gpu_totals"]["influence_solves"], 4)

    def test_missing_and_duplicate_work(self):
        g = self.records[1]["gpu"]
        g["influence_cache_hits"] = 0
        self.assertRaisesRegex(
            ValueError, "missing influence", sharing, self.records, "cuda_sparse"
        )
        g["influence_solves"] = 1
        self.assertRaisesRegex(ValueError, "only two", sharing, self.records, "cuda_sparse")

    def test_inconsistent_gravity(self):
        self.records[0]["gravity_reused"] = True
        self.assertRaisesRegex(ValueError, "gravity reuse", sharing, self.records, "condensed")
        del self.records[1]["gravity_reused"]
        self.assertRaisesRegex(ValueError, "mixed result", sharing, self.records, "cuda_sparse")

    def test_digest_covers_responses_and_convergence(self):
        result = {
            "history": {"a": 2.0},
            "accepted": [1],
            "cutbacks": [],
            "steps": 1,
            "dynamic_factorizations": 2,
        }
        original = response_hash(result)
        self.assertEqual(
            original, response_hash(dict(result, profile={}, gpu={}, gravity_reused=True))
        )
        for key in result:
            self.assertNotEqual(original, response_hash(dict(result, **{key: None})), key)
