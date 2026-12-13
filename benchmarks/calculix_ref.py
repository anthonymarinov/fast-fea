"""CalculiX C3D4 deck and final converged .dat output reader."""
import re
import numpy as np
from problem import BULK, MU, cube, lift


def write_deck(path, n, case, load, steps, iterative=False):
    points, elements = cube(n)
    target = lift(points, case, load)
    with open(path, 'w') as f:
        f.write('*HEADING\nfast-fea unit cube\n*NODE, NSET=ALLN\n')
        for i, (x, y, z) in enumerate(points, 1):
            f.write(f'{i},{x:.15g},{y:.15g},{z:.15g}\n')
        f.write('*ELEMENT,TYPE=C3D4,ELSET=SOLID\n')
        for i, (a, b, c, d) in enumerate(elements+1, 1):
            f.write(f'{i},{a},{b},{c},{d}\n')
        f.write('*SOLID SECTION,ELSET=SOLID,MATERIAL=RUBBER\n*MATERIAL,NAME=RUBBER\n')
        f.write(f'*HYPERELASTIC,NEO HOOKE\n{MU/2},{2/BULK}\n')
        linear = ',SOLVER=ITERATIVE SCALING' if iterative else ',SOLVER=SPOOLES'
        f.write(f'*STEP,NLGEOM\n*STATIC,DIRECT{linear}\n')
        f.write(f'{1/steps:.15g},1\n*BOUNDARY\n')
        for i in np.flatnonzero((points[:, 0] == 0) | (points[:, 0] == 1)):
            for k, u in enumerate(target[i], 1):
                f.write(f'{i+1},{k},{k},{u:.15g}\n')
        f.write(f'*NODE PRINT,NSET=ALLN,FREQUENCY={steps}\nU,RF\n*END STEP\n')


def read_dat(path, nn):
    blocks = {}
    name = None
    for line in path.read_text().splitlines():
        if 'for set ALLN and time' in line:
            name = line.strip().split()[0]
            t = float(line.split()[-1])
            if abs(t - 1) < 1e-8:
                blocks[name] = np.full((nn, 3), np.nan)
            else:
                name = None
        elif name and re.match(r'^\s*\d+\s', line):
            i, a, b, c = line.split()
            blocks[name][int(i)-1] = [float(a), float(b), float(c)]
    u, f = blocks['displacements'], blocks['forces']
    if not (np.isfinite(u).all() and np.isfinite(f).all()):
        raise ValueError("incomplete CalculiX field")
    return u, f
