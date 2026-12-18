"""Regenerate the small independent reference fields used by the Rust tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from problem import cube, lift
from run import assemble

ROOT = Path(__file__).resolve().parents[1]


def transient_reference():
    """Use explicit displacement recurrence and globally scattered tetrahedron forces."""
    n, steps, duration, load, density = 3, 40, 0.5, 0.3, 1.25
    points, tets = cube(n)
    ends = (points[:, 0] == 0) | (points[:, 0] == 1)
    prescribed = lift(points[ends], 'twist', load)
    mass = density * np.bincount(tets.ravel())[:, None] / (4 * len(tets))
    dt = duration / steps
    previous = np.zeros_like(points)
    current = np.zeros_like(points)
    for k in range(steps + 1):
        energy, _, force = assemble(points, tets, current)
        following = 2*current - previous - dt**2 * force / mass
        fraction = min(1., 2*(k+1)/steps)
        following[ends] = prescribed * (6*fraction**5 - 15*fraction**4 + 10*fraction**3)
        if k == steps:
            break
        previous, current = current, following
    velocity = (following - previous) / (2*dt)
    fixture = dict(n=n, steps=steps, duration=duration, load=load, density=density,
                   ramp_time=duration/2, u=current.tolist(), v=velocity.tolist(),
                   strain_energy=float(energy), kinetic_energy=float(0.5*np.sum(mass*velocity**2)),
                   reaction=force[points[:, 0] == 1].sum(axis=0).tolist())
    path = ROOT/'tests/reference/transient-twist-n3.json'
    path.write_text(json.dumps(fixture, separators=(',', ':'))+'\n')


def main():
    transient_reference()
    fixture = dict(n=4, steps=2, mu=1., bulk=4., linear='sparsecholesky', cases={})
    with tempfile.TemporaryDirectory() as tmp:
        field = Path(tmp)/'u.txt'
        for case, load in [('compression', .16), ('twist', .55)]:
            cmd = [sys.executable, str(ROOT/'benchmarks/ngsolve_ref.py'),
                   '--case', case, '--n', '4', '--steps', '2', '--threads', '1',
                   '--tol', '1e-12', '--load', str(load), '--linear', 'sparsecholesky',
                   '--field', str(field)]
            out = subprocess.check_output(cmd, text=True, env=dict(os.environ, OPENBLAS_NUM_THREADS='1'))
            reference = json.loads(out.strip().splitlines()[-1])
            fixture['ngsolve'] = reference['version']
            fixture['cases'][case] = dict(load=load, energy=reference['energy'],
                                          reaction=reference['reaction'], u=np.loadtxt(field).tolist())
    path = ROOT/'tests/reference/ngsolve-n4.json'
    path.write_text(json.dumps(fixture, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
