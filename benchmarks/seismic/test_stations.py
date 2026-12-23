"""Pin the recorded signals and check the kinematics without OpenSees or CUDA."""

import hashlib
import json
import unittest

import stations
from cases import DOFS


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
            self.assertNotIn(a, ends)
            self.assertEqual(joints[a], joints[b])
            self.assertEqual(constraints[b]["master"], a)
            self.assertEqual(set(constraints[b]["dofs"]), set(DOFS) - {spring["axis"]})
            ends.remove(b)
