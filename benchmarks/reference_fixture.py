"""Regenerate the small, independent oracle used by the Rust-only test suite."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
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
