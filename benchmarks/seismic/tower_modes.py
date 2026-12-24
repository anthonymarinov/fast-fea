"""Independent initial elastic modal screen of the tower in OpenSeesPy."""

import argparse
import math
from pathlib import Path

from measure import require
from opensees_compare import save
from parallel import fingerprint
from tower import generate


def modes(divisions, count):
    from reference import build, ops

    model, data = generate(divisions=divisions)
    ops.setNumThreads(1)
    try:
        tags = build(model)
        ops.test("NormDispIncr", 1e-12, 30)
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Newton")
        ops.analysis("Static")
        values = ops.eigen("-genBandArpack", count)
        require(
            len(values) == count and all(x > 0 and math.isfinite(x) for x in values),
            "invalid eigenvalues",
        )
        floors = [tags[k] for k in data["watch"][:-1]]
        participation = []
        for i in range(1, count + 1):
            ratios = []
            for j in (1, 2, 6):
                q = [ops.nodeEigenvector(k, i, j) for k in floors]
                ratios.append(sum(q) ** 2 * ops.nodeMass(floors[0], j) / len(floors))
            participation.append(ratios)
        return {
            "divisions": divisions,
            "model_hash": fingerprint(model),
            "opensees": ops.version(),
            "period_s": [math.tau / math.sqrt(x) for x in values],
            "effective_fraction_xy_rz": participation,
        }
    finally:
        ops.wipe()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    save(args.out, [modes(d, 24 if d == 6 else 3) for d in (1, 3, 6)])
