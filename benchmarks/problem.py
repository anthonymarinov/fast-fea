"""Independent reference mesh and kinematic boundary data for the unit cube."""
from itertools import permutations
import numpy as np

MU = 1.0
BULK = 4.0


def cube(n):
    z, y, x = np.indices((n + 1,) * 3)
    points = np.stack([x, y, z], axis=-1).reshape(-1, 3) / n
    origins = (x + (n + 1) * (y + (n + 1) * z))[:-1, :-1, :-1].ravel()
    stride = [1, n + 1, (n + 1)**2]
    parts = []
    for perm in permutations(range(3)):
        offsets = np.r_[0, np.cumsum([stride[i] for i in perm])]
        tet = origins[:, None] + offsets
        if perm in ((0, 2, 1), (1, 0, 2), (2, 1, 0)):
            tet = tet[:, [0, 2, 1, 3]]
        parts.append(tet)
    return points, np.ascontiguousarray(np.concatenate(parts), dtype=np.int32)


def lift(points, case, load):
    x, y, z = points.T
    u = np.zeros_like(points)
    if case == "compression":
        u[:, 0] = -load * x
    elif case == "twist":
        u[:, 1] = x * ((np.cos(load) - 1) * (y - .5) - np.sin(load) * (z - .5))
        u[:, 2] = x * (np.sin(load) * (y - .5) + (np.cos(load) - 1) * (z - .5))
    else:
        raise ValueError(case)
    return u
