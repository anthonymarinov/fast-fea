"""Independent checks of the reference-field postprocessor and timing summaries."""
import copy
import unittest
import numpy as np
from problem import BULK, MU, cube
from run import independent_physics
from summary import compatible, grouped


class FieldChecks(unittest.TestCase):
    def test_uniform_dilation(self):
        points, tets = cube(4)
        stretch = 1.13
        values = independent_physics(points, tets, (stretch-1)*points)
        volume_ratio = stretch**3
        expected_energy = BULK/2*(volume_ratio-1)**2
        expected_piola = BULK*(volume_ratio-1)*stretch**2
        self.assertAlmostEqual(values['energy'], expected_energy, places=13)
        self.assertAlmostEqual(values['min_j'], volume_ratio, places=13)
        np.testing.assert_allclose(values['reaction'], [expected_piola,0,0], atol=1e-13)

    def test_finite_shear_and_element_inversion(self):
        points, tets = cube(3)
        u = np.zeros_like(points)
        u[:, 1] = .35*points[:, 0]
        values = independent_physics(points, tets, u)
        self.assertAlmostEqual(values['energy'], MU*.35**2/2, places=13)
        u[:, 0] = -2*points[:, 0]
        with self.assertRaisesRegex(ValueError, 'inverted'):
            independent_physics(points, tets, u)


class TimingChecks(unittest.TestCase):
    def setUp(self):
        self.report = dict(threads=8, increments=2, tol=1e-8, mu=MU, bulk=BULK,
                           host=dict(cpu='cpu', gpu='gpu', affinity=list(range(8))),
                           solvers=['cpu'], repeats=2, cases={'twist': dict(
                               n=2, load=.55, elements=48, dofs=81, samples=[
                                   dict(solver='cpu', repeat=i, wall_s=1.) for i in (1,2)])})

    def test_requires_complete_repetitions(self):
        self.assertEqual(len(grouped(self.report,'twist')['cpu']), 2)
        self.report['cases']['twist']['samples'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            grouped(self.report, 'twist')

    def test_catches_material_and_geometry_changes(self):
        for field in ['bulk','n']:
            other = copy.deepcopy(self.report)
            section = other if field == 'bulk' else other['cases']['twist']
            section[field] += 1
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                compatible(self.report, other)


if __name__ == '__main__':
    unittest.main()
