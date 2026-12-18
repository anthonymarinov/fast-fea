"""Independent checks of the reference-field postprocessor and timing summaries."""
import copy
import unittest
import numpy as np
from problem import BULK, MU, cube
from run import independent_physics
from summary import compatible, grouped
from transient import transient_checks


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


class TransientChecks(unittest.TestCase):
    def setUp(self):
        self.points, self.tets = cube(2)
        self.u = np.zeros_like(self.points)
        self.u[:, 1] = 0.2*self.points[:, 0]
        self.obs = independent_physics(self.points, self.tets, self.u)
        self.raw = dict(analysis='transient', case='patch', n=2, steps=20, sample_every=10,
                        probe_node=13, history=[])
        for i in (0, 10, 20):
            t = i/20
            self.raw['history'].append(dict(step=i, time=t, min_j=1, strain_energy=.02*t*t,
                kinetic_energy=.0075, external_work=.02*t*t, energy_balance=0,
                reaction=self.obs['reaction'], torque_x=self.obs['torque_x'], probe_u=t*self.u[13], probe_v=self.u[13]))

    def check(self, v):
        return transient_checks('patch', self.points, self.tets, self.u, v, self.raw, self.obs, 20, .2)

    def test_checks_velocity_and_intermediate_work(self):
        self.assertAlmostEqual(self.check(self.u)['kinetic_energy'], .0075)
        with self.assertRaises(AssertionError):
            self.check(self.u * .99)
        self.raw['history'][1].update(external_work=.004, energy_balance=.001)
        with self.assertRaisesRegex(ValueError, 'work/energy'):
            self.check(self.u)

    def test_rejects_missing_sample(self):
        self.raw['history'].pop(1)
        with self.assertRaises(AssertionError):
            self.check(self.u)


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

    def test_old_equilibrium_baseline_is_incompatible_with_transient(self):
        compatible(self.report, dict(self.report, analysis='static'))
        with self.assertRaisesRegex(ValueError, 'incompatible analysis'):
            compatible(self.report, dict(self.report, analysis='transient'))

    def test_catches_material_and_geometry_changes(self):
        for field in ['bulk','n']:
            other = copy.deepcopy(self.report)
            section = other if field == 'bulk' else other['cases']['twist']
            section[field] += 1
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                compatible(self.report, other)


if __name__ == '__main__':
    unittest.main()
