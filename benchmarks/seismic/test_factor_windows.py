"""Exercise factor matching without Nsight or a GPU."""

import sqlite3
import unittest

from factor_windows import analyze


class FactorWindows(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                shortName INTEGER, start INTEGER, end INTEGER, streamId INTEGER,
                gridX INTEGER, contextId INTEGER, deviceId INTEGER
            );
            INSERT INTO StringIds VALUES (1, 'frame_project'), (2, 'getrf_pivot');
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (1,0,100,1,9,1,0), (2,100,120,1,6,1,0),
                (1,150,200,1,9,1,0), (2,201,220,1,6,1,0),
                (1,10000,10100,2,9,1,0), (2,10100,10500,2,6,1,0),
                (1,100,202,3,16,1,0), (2,203,207,3,8,1,0);
        """)

    def test_inclusive_window_counts_distinct_other_streams_at_same_order(self):
        r = analyze(self.db, 3, 4)
        self.assertEqual(r["rank_counts"], {6: 3, 8: 1})
        self.assertEqual(r["possible_peers"][5][1], 0)
        self.assertEqual(r["possible_peers"][10], {1: 3, 3: 0, 7: 0, 10: 0})

    def test_short_and_warp_projections_share_a_trace(self):
        self.db.execute("INSERT INTO StringIds VALUES (3, 'frame_project_short')")
        self.db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName=3, gridX=2 WHERE streamId=3 AND shortName=1"
        )
        self.db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=33 WHERE streamId=3 AND shortName=2"
        )
        self.assertEqual(analyze(self.db, 3, 4)["rank_counts"], {6: 3, 33: 1})
        self.db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=32 WHERE streamId=3 AND shortName=2"
        )
        self.assertRaisesRegex(ValueError, "GETRF", analyze, self.db, 3, 4)

    def test_mismatched_activity(self):
        self.assertRaisesRegex(ValueError, "incomplete", analyze, self.db, 3, 5)
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=12 WHERE shortName=2")
        self.assertRaisesRegex(ValueError, "GETRF", analyze, self.db, 3, 4)

    def test_missing_projection(self):
        self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE shortName=1")
        self.assertRaisesRegex(ValueError, "without a projection", analyze, self.db, 3, 4)
