"""Independent checks for the explicit time histories and terminal fields."""
import numpy as np

from problem import BULK, MU, lift

CASES = {'vibration': (0.0001, 24), 'patch': (0.25, 20),
         'compression': (0.06, 28), 'twist': (0.25, 32)}


def transient_checks(case, points, tets, u, v, raw, obs, steps, load):
    """Check a unit-density, unit-duration run before accepting its timing."""
    if raw['analysis'] != 'transient' or raw['case'] != case or raw['steps'] != steps:
        raise ValueError('Unexpected transient problem or step count')
    if v.shape != u.shape or not np.isfinite(v).all():
        raise ValueError('Invalid final velocity field')
    n = raw['n']
    history = raw['history']
    times = np.array([frame['time'] for frame in history])
    indices = np.array([frame['step'] for frame in history])
    expected = np.r_[np.arange(0, steps, raw['sample_every']), steps]
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_allclose(times, indices/steps, rtol=0, atol=1e-13)
    if min(frame['min_j'] for frame in history) <= 0:
        raise ValueError('Nonpositive transient Jacobian')
    strain = np.array([frame['strain_energy'] for frame in history])
    kinetic = np.array([frame['kinetic_energy'] for frame in history])
    work = np.array([frame['external_work'] for frame in history])
    balance = strain + kinetic - strain[0] - kinetic[0] - work
    np.testing.assert_allclose([frame['energy_balance'] for frame in history], balance, atol=1e-14)
    peak = float(np.max(strain + kinetic))
    if not np.isfinite(peak) or peak <= 0 or np.max(np.abs(balance)) > 0.005 * peak:
        raise ValueError('Transient work/energy balance exceeds 0.5% of peak energy')

    # Each of the four vertices receives a quarter of each incident tet's mass.
    mass = np.bincount(tets.ravel(), minlength=len(points)) / (4 * len(tets))
    expected_kinetic = 0.5 * np.sum(mass * np.sum(v*v, axis=1))
    np.testing.assert_allclose(kinetic[-1], expected_kinetic, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(strain[-1], obs['energy'], rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(history[-1]['reaction'], obs['reaction'], rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(history[-1]['torque_x'], obs['torque_x'], rtol=1e-8, atol=1e-12)
    probe = raw['probe_node']
    np.testing.assert_allclose(history[-1]['probe_u'], u[probe], atol=1e-13)
    np.testing.assert_allclose(history[-1]['probe_v'], v[probe], atol=1e-13)

    x = points[:, 0]
    ends = (x == 0) | (x == 1)
    if case == 'patch':
        target = np.zeros_like(points)
        target[:, 1] = load*x
        np.testing.assert_allclose(u, target, atol=1e-11, rtol=0)
        np.testing.assert_allclose(v, target, atol=1e-10, rtol=0)
        np.testing.assert_allclose(work, 0.5*MU*(load*times)**2, atol=1e-12)
    elif case == 'vibration':
        # Small-amplitude guided mode, with the mesh's lumped-mass dispersion.
        speed = np.sqrt(BULK + 4*MU/3)
        omega_h = 2*n*speed*np.sin(np.pi/(2*n))
        expected_probe = load * np.sin(np.pi*x[probe]) * np.cos(omega_h * times)
        np.testing.assert_allclose([s['probe_u'][0] for s in history], expected_probe,
                                   rtol=0, atol=load*(0.001 + 20/steps**2))
        np.testing.assert_allclose(u[ends], 0., atol=1e-14)
        np.testing.assert_allclose(work, 0., atol=1e-14)
    else:
        np.testing.assert_allclose(u[ends], lift(points[ends], case, load), atol=1e-13)
        np.testing.assert_allclose(v[ends], 0., atol=1e-13)
        np.testing.assert_allclose(work[times >= 0.5], work[-1], atol=1e-13)
    return dict(kinetic_energy=float(expected_kinetic),
                max_balance_over_peak=float(np.max(np.abs(balance))/peak))
