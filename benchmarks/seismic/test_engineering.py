import copy
import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

import lab_results
import shake_table as lab
from opensees_compare import read


class Evidence(unittest.TestCase):
    def test_calibration_and_holdout_are_bound_to_the_archive(self):
        data = read(lab_results.LAB)
        columns = read(lab_results.COLUMNS)
        lab_results.verify(data, columns)
        for path, value in [
            (("training",), lab.TESTS[0]),
            (("parameters", 1), 5000),
            (("tests", 1, "file"), lab.TRAIN),
            (("tests", 0, "samples"), 1),
            (("controls", 0, "modal_max_errors", 0), 1e-5),
            (("tests", 7, "scores", "roof_m_s2", "peak_error_pct"), 0.0),
            (("tests", 4, "scores", "story1_mm", "correlation"), float("nan")),
        ]:
            broken = copy.deepcopy(data)
            row = broken
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                lab_results.verify(broken, columns)
        with self.assertRaises(ValueError):
            lab_results.verify(data, columns[:-1])

    def test_guide_stiffness_and_mass_scaling(self):
        model = lab.frame([1480, 4170, 1.45, 1.2, 0.001])
        self.assertEqual([node["mass"][0] for node in model["nodes"][1:]], [1000, 1450])
        for member, h, k in zip(model["members"], (2.02, 1.76), (1480, 4170), strict=True):
            s = member["section"]
            self.assertAlmostEqual(12 * s["e"] * s["iz"] / h**3, 1000 * k)


@unittest.skipUnless(
    importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"),
    "optional lab dependencies",
)
class Measurements(unittest.TestCase):
    def test_grid_units_polarity_and_time_alignment(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(Path(tmp) / "test.zip", "w") as z:
                for t in (0.0025, 0.005):
                    z.writestr(
                        str(t), ",".join(lab.COLUMNS) + f"\n0,0,0,0,0,0,0\n{t},1,2,3,4,6,9\n"
                    )
            with zipfile.ZipFile(Path(tmp) / "test.zip") as z:
                x = lab.read_capture(z, "0.0025")
                np.testing.assert_allclose(lab.instruments(x)[1], [1, 1.5, -1, -1.5])
                with self.assertRaises(ValueError):
                    lab.read_capture(z, "0.005")
        y = np.array([0.0, 1.0, -2.0, 1.0])
        self.assertAlmostEqual(lab.score(-y, y)["relative_l2"], 2.0)
        self.assertAlmostEqual(lab.score(-y, y)["peak_error_pct"], 0.0)
        with self.assertRaises(ValueError):
            lab.verify_solver(np.zeros((4, 4)), np.eye(4))

    def test_modal_solution_matches_direct_trapezoidal_integration(self):
        import numpy as np

        p = [1500.0, 4250.0, 1.6, 1.4, 0.0001]
        ground = np.sin(np.arange(150) * 0.1)
        k = np.array([[5750.0, -4250.0], [-4250.0, 4250.0]])
        m = np.diag([1.0, 1.6])
        c = p[3] * m + p[4] * k
        dt = lab.DT
        u = v = a = np.zeros(2)
        expected = []
        for g in ground:
            vp = v + a * dt / 2
            up = u + (v + vp) * dt / 2
            a = np.linalg.solve(
                m + c * dt / 2 + k * dt**2 / 4, -g * m.sum(axis=1) - c @ vp - k @ up
            )
            v = vp + dt / 2 * a
            u = up + dt**2 / 4 * a
            expected.append([*list(a + g), 1000 * u[0], 1000 * (u[1] - u[0])])
        np.testing.assert_allclose(lab.response(p, ground), expected, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
