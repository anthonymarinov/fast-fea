"""Check Nsight classification independently of GPU or profiler availability."""

import sqlite3
import unittest

from block_profile import submissions, summarize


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

    def make_trace(self):
        self.db.executescript("""
            ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD graphId INTEGER;
            ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD correlationId INTEGER;
            UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=1 WHERE shortName=1;
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(nameId INTEGER, start INTEGER, end INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(copyKind INTEGER, bytes INTEGER, start INTEGER, end INTEGER);
            INSERT INTO StringIds VALUES (6,'cuLaunchKernel'), (7,'cuGraphLaunch'),
                (8,'cuMemcpyDtoHAsync_v2'), (9,'cudaLaunchKernel_v7000');
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (6,0,2), (7,5,8), (7,8,10), (8,10,40), (9,50,90);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (1,1,10,11,3,2), (3,1,11,12,3,2), (1,1,12,13,3,3), (3,1,13,14,3,3),
                (1,2,14,16,NULL,4), (2,1,16,17,NULL,5);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (1,40,1,3), (2,16,20,22), (2,4,25,26), (8,8,28,30);
        """)
        return {
            "graph_builds": 1,
            "graph_launches": 2,
            "block_stages": 2,
            "host_to_device_bytes": 40,
            "device_to_host_bytes": 20,
        }

    def test_graphs_count_one_submission_per_replay_and_exclude_batches(self):
        gpu = self.make_trace()
        data = submissions(self.db, gpu)
        self.assertEqual(data["correction_submissions"], 3)
        self.assertEqual(data["graph_kernels"], 4)
        self.assertEqual(data["driver_api"]["cuLaunchKernel"]["calls"], 1)
        self.assertEqual(data["driver_api"]["cuMemcpyDtoHAsync"]["time_ns"], 30)
        self.assertEqual(
            data["device_copies"]["device_to_host"], {"copies": 2, "bytes": 20, "time_ns": 3}
        )
        self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE nameId=7")
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphId=NULL,correlationId=rowid")
        del gpu["graph_builds"], gpu["graph_launches"]
        self.assertEqual(submissions(self.db, gpu)["correction_submissions"], 5)

    def test_missing_launch_node_or_copy_fails_the_trace(self):
        gpu = self.make_trace()
        with self.assertRaisesRegex(ValueError, "launch mismatch"):
            submissions(self.db, {**gpu, "graph_launches": 3})
        with self.assertRaisesRegex(ValueError, "incomplete device_to_host"):
            submissions(self.db, {**gpu, "device_to_host_bytes": 21})
        self.db.execute(
            "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=2 AND shortName=1"
        )
        with self.assertRaisesRegex(ValueError, "incomplete graph node"):
            submissions(self.db, gpu)
        self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=2")
        with self.assertRaisesRegex(ValueError, "missing graph replay"):
            submissions(self.db, gpu)
