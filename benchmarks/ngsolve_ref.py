"""NGSolve P1 reference using automatic differentiation with block Jacobi PCG or sparse Cholesky."""
import argparse
import json
import time
import netgen.meshing as nm
import ngsolve as ng
import numpy as np
from problem import BULK, MU, cube, lift


def solve(n, case, load, steps, threads, field, tol, linear):
    ng.SetNumThreads(threads)
    ng.ngsglobals.msg_level = 0
    points, tets = cube(n)
    mesh = nm.Mesh(dim=3)
    mesh.AddPoints(points)
    region = mesh.AddRegion("solid", dim=3)
    # Netgen uses negative signed tetrahedron orientation.
    mesh.AddElements(3, region, np.ascontiguousarray(tets[:, [1, 0, 2, 3]]), base=0)
    mesh = ng.Mesh(mesh)
    space = ng.H1(mesh, order=1, dim=3)
    state = ng.GridFunction(space)
    values = state.vec.FV().NumPy().reshape(-1, 3)
    fixed = (points[:, 0] == 0) | (points[:, 0] == 1)
    free = ng.BitArray(space.FreeDofs())
    for i in np.flatnonzero(fixed):
        free.Clear(int(i))
    v = space.TrialFunction()
    F = ng.Id(3) + ng.Grad(v)
    J = ng.Det(F)
    density = MU / 2 * (J**(-2/3) * ng.InnerProduct(F, F) - 3) + BULK / 2 * (J-1)**2
    form = ng.BilinearForm(space, symmetric=True)
    form += ng.Variation(density * ng.dx)
    residual = state.vec.CreateVector()
    boundary_lift = lift(points, case, load)
    start = time.perf_counter()
    count = 0
    cg_steps = 0
    with ng.TaskManager():
        for _ in range(steps):
            values[:] += boundary_lift / steps
            for iteration in range(25):
                form.Apply(state.vec, residual)
                r = residual.FV().NumPy().reshape(-1, 3)
                if np.linalg.norm(r[~fixed]) <= tol * MU / n:
                    break
                form.AssembleLinearization(state.vec)
                if linear == "cg":
                    pre = form.mat.CreateSmoother(free, GS=False)
                    solver = ng.CGSolver(form.mat, pre, tol=1e-3, maxiter=2000)
                    update = solver.Solve(residual)
                    if solver.iterations >= 2000:
                        raise RuntimeError("NGSolve PCG failed to converge")
                    cg_steps += solver.iterations - 1  # initial norm counts as a check
                    state.vec.data -= update
                else:
                    inverse = form.mat.Inverse(freedofs=free, inverse="sparsecholesky")
                    state.vec.data -= inverse * residual
                count += 1
            else:
                raise RuntimeError("NGSolve failed to converge")
        energy = form.Energy(state.vec)
    elapsed = time.perf_counter() - start
    np.savetxt(field, values, fmt="%.16g")
    right = points[:, 0] == 1
    print(json.dumps(dict(energy=energy, reaction=r[right].sum(axis=0).tolist(),
                          newton=count, cg=cg_steps, linear=linear, solve_s=elapsed, version=ng.__version__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name, typ in [('n', int), ('case', str), ('load', float), ('steps', int),
                      ('threads', int), ('field', str), ('tol', float)]:
        p.add_argument('--' + name, type=typ, required=True)
    p.add_argument("--linear", choices=["cg", "sparsecholesky"], default="sparsecholesky")
    solve(**vars(p.parse_args()))
