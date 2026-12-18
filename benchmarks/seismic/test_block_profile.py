"""Check Nsight classification independently of GPU or profiler availability."""

import sqlite3
import unittest

from block_profile import summarize


class BlockProfile(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                shortName INTEGER, gridY INTEGER, start INTEGER, end INTEGER
            );
            INSERT INTO StringIds VALUES
                (1, 'frame_rows'), (2, 'frame_rows_many'), (3, 'frame_coupling'),
                (4, 'frame_coupling_many'), (5, 'frame_project');
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1,1,0,10), (5,125,15,115);
        """)

    def test_old_grid_layout(self):
        self.db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1,125,120,150)")
        result = summarize(self.db)
        self.assertEqual(result["total_kernel_ns"], 140)
        self.assertEqual(result["correction"], {"launches": 1, "time_ns": 10})
        self.assertEqual(result["influence"], {"launches": 1, "time_ns": 30})

    def test_single_tile_is_still_a_batch(self):
        self.db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2,1,120,150), (3,1,150,155), (4,1,155,160)"
        )
        result = summarize(self.db)
        self.assertEqual(result["total_kernel_ns"], 150)
        self.assertEqual(result["correction"], {"launches": 2, "time_ns": 15})
        self.assertEqual(result["influence"], {"launches": 2, "time_ns": 35})

    def test_incomplete_trace(self):
        self.assertRaisesRegex(ValueError, "missing influence", summarize, self.db)

    def test_unrelated_grids_are_grouped_separately(self):
        self.db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (4,2,120,145), (5,1,150,160)"
        )
        result = summarize(self.db)
        self.assertEqual(
            result["other_kernels"], {"frame_project": {"launches": 2, "time_ns": 110}}
        )
        self.assertEqual(result["total_kernel_ns"], 145)

    def test_invalid_timing(self):
        self.db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1,3,120,0)")
        self.assertRaisesRegex(ValueError, "invalid kernel activity", summarize, self.db)
