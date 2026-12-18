#!/usr/bin/env python3
"""Time fresh solver processes sequentially, then validate their final fields."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from calculix_ref import read_dat, write_deck
from problem import BULK, MU, cube, lift
from transient import CASES as TRANSIENT_CASES, transient_checks

ROOT = Path(__file__).resolve().parents[1]
CASES = {'twist': (.55, 32), 'compression': (.16, 28)}
SOLVERS = ['cpu1', 'cpu', 'cuda', 'ngsolve', 'calculix', 'ngsolve-cg', 'calculix-cg']


def command_output(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
    except OSError:
        return ''


def assemble(points, tets, u):
    """Integrate the energy and assemble Piola tractions from the exported field."""
    force = np.zeros_like(u)
    energy = 0.
    min_j = np.inf
    for start in range(0, len(tets), 8192):
        nodes = tets[start:start+8192]
        X = points[nodes]
        D = (X[:, 1:] - X[:, :1]).transpose(0, 2, 1)
        grad = np.linalg.inv(D)
        vol = np.linalg.det(D) / 6
        assert np.all(vol > 0)
        current = X + u[nodes]
        F = (current[:, 1:] - current[:, :1]).transpose(0, 2, 1) @ grad
        J = np.linalg.det(F)
        if not np.all(J > 0):
            raise ValueError('inverted element in exported field')
        min_j = min(min_j, float(J.min()))
        i1 = np.sum(F*F, axis=(1, 2))
        scale = MU * J**(-2/3)
        energy += np.sum(vol * ((scale*i1 - 3*MU) + BULK*(J-1)**2) / 2)
        H = np.linalg.inv(F).transpose(0, 2, 1)
        P = scale[:, None, None]*F + (BULK*J*(J-1)-scale*i1/3)[:, None, None]*H
        grad = np.concatenate([-grad.sum(axis=1, keepdims=True), grad], axis=1)
        nodal = vol[:, None, None] * (grad @ P.transpose(0, 2, 1))
        for a in range(4):
            np.add.at(force, nodes[:, a], nodal[:, a])
    return energy, min_j, force


def independent_physics(points, tets, u):
    energy, min_j, force = assemble(points, tets, u)
    right = points[:, 0] == 1
    arm = (points+u)[right] - [1, .5, .5]
    return dict(energy=float(energy), min_j=min_j, reaction=force[right].sum(axis=0).tolist(),
                torque_x=float(np.cross(arm, force[right])[:, 0].sum()),
                free_residual=float(np.linalg.norm(force[(points[:, 0] > 0) & ~right])))


def relative(a, b):
    return float(np.linalg.norm(np.asarray(a)-b) / max(np.linalg.norm(b), 1.e-30))


def checked(test, message):
    if not test:
        raise RuntimeError(message)


def run(args):
    transient = args.analysis == 'transient'
    cases = TRANSIENT_CASES if transient else CASES
    if args.steps is None:
        args.steps = 256 if transient else 2
    if args.cases is None:
        args.cases = ','.join(cases) if transient else 'compression,twist'
    if args.solvers is None:
        args.solvers = 'cpu,cuda,cpu1' if transient else 'cpu,cuda,ngsolve-cg,calculix-cg,cpu1'
    solvers = args.solvers.split(',')
    checked(set(args.cases.split(',')) <= cases.keys(), 'unknown case for this analysis')
    if transient:
        checked(set(solvers) <= {'cpu', 'cpu1', 'cuda'}, 'transient solvers are cpu, cpu1 and cuda')
    checked(len(solvers) == len(set(solvers)) and set(solvers) <= set(SOLVERS), 'unknown/duplicate solver')
    checked(solvers[0] == 'cpu', 'first solver must be cpu for the accuracy anchor')
    checked(args.repeats > 0 and args.steps > 0 and args.threads > 0, 'positive runs/increments/threads required')
    if args.cpus:
        os.sched_setaffinity(0, {int(i) for i in args.cpus.split(',')})
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS=str(args.threads),
               CCX_NPROC_EQUATION_SOLVER=str(args.threads), CCX_NPROC_STIFFNESS=str(args.threads))
    binary = str(args.binary.resolve())
    ccx = shutil.which(args.ccx)
    if any(s.startswith('calculix') for s in solvers) and not ccx:
        raise SystemExit('CalculiX executable missing; supply --ccx')
    if ccx:
        ccx = str(Path(ccx).resolve())
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    run_dir = args.work.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    cpu = re.search(r'^model name\s*:\s*(.*)$', Path('/proc/cpuinfo').read_text(), re.M)
    result = dict(analysis=args.analysis, host=dict(cpu=cpu.group(1), affinity=sorted(os.sched_getaffinity(0)), os=platform.platform(),
                            gpu=command_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                                '--format=csv,noheader']),
                            rust=command_output(['rustc', '-V']), device_rust=command_output(['rustc','+' + os.environ.get('FEA_NIGHTLY','nightly'),'-V']),
                            binary_sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
                            ccx=command_output([ccx, '-v']) if ccx else None,
                            numpy=np.__version__, python=sys.version.split()[0]),
                  threads=args.threads, repeats=args.repeats, solvers=solvers, increments=args.steps, tol=args.tol,
                  mu=MU, bulk=BULK, timing='fresh process wall, with field output; no build, deck generation, or postprocessing',
                  case_order=args.cases.split(','), cases={})
    for case in args.cases.split(','):
        load, default_n = cases[case]
        n = args.n or default_n
        points, tets = cube(n)
        nn = len(points)
        directory = run_dir / f'transient-{case}-{n}' if transient else run_dir / f'{case}-{n}'
        directory.mkdir(exist_ok=True)
        for name in solvers:
            if name.startswith('calculix'):
                write_deck(directory/f'{name}.inp', n, case, load, args.steps, iterative=name=='calculix-cg')
        data = result['cases'][case] = dict(n=n, elements=len(tets), dofs=3*nn, load=load, samples=[])
        reference = obs_ref = None
        fixed = (points[:, 0] == 0) | (points[:, 0] == 1)
        if not transient:
            prescribed = lift(points[fixed], case, load)
        # Rotate the order after the first round to spread cache and thermal effects.
        for rep in range(args.repeats):
            order = solvers[rep % len(solvers):] + solvers[:rep % len(solvers)]
            for solver in order:
                field = directory/f'{solver}.txt'
                common = ['--case', case, '--n', str(n), '--steps', str(args.steps),
                          '--load', str(load), '--tol', str(args.tol), '--field', str(field)]
                if transient:
                    velocity = directory/f'{solver}-velocity.txt'
                    common.extend(['--analysis', 'transient', '--duration', '1',
                                   '--velocity-field', str(velocity)])
                    if case in ('compression', 'twist'):
                        common.extend(['--ramp-time', '0.5'])
                if solver.startswith('calculix'):
                    cmd = [ccx, solver]
                    for suffix in ['dat', 'sta']:
                        (directory/f'{solver}.{suffix}').unlink(missing_ok=True)
                elif solver.startswith('ngsolve'):
                    cmd = [sys.executable, str(ROOT/'benchmarks/ngsolve_ref.py'), *common, '--threads', str(args.threads),
                           '--linear', 'cg' if solver=='ngsolve-cg' else 'sparsecholesky']
                else:
                    mode = 'cuda' if solver == 'cuda' else 'cpu'
                    cmd = [binary, *common, '--backend', mode, '--threads', str(1 if solver=='cpu1' else args.threads)]
                log = directory/f'{solver}-{rep}.log'
                start = time.perf_counter()
                with log.open('w') as f:
                    proc = subprocess.run(cmd, cwd=directory, env=env, stdout=f, stderr=subprocess.STDOUT)
                wall = time.perf_counter()-start
                checked(proc.returncode == 0, f'{solver} failed, see {log}')
                if solver.startswith('calculix'):
                    checked('Job finished' in log.read_text(), 'CalculiX did not finish')
                    u, force = read_dat(directory/f'{solver}.dat', nn)
                    raw = dict(reaction=force[points[:, 0]==1].sum(axis=0).tolist(),
                               increments=np.loadtxt(directory/f'{solver}.sta', skiprows=2, ndmin=2).tolist())
                    np.savetxt(field,u)
                else:
                    u = np.loadtxt(field)
                    raw = json.loads(log.read_text().strip().splitlines()[-1])
                checked(u.shape==(nn,3) and np.isfinite(u).all(), 'invalid solution field')
                obs = independent_physics(points,tets,u)
                if transient:
                    v = np.loadtxt(velocity)
                    obs.pop('free_residual')  # The free nodes generally have nonzero acceleration.
                    obs.update(transient_checks(case, points, tets, u, v, raw, obs, args.steps, load))
                    if reference is None:
                        reference, velocity_ref = u, v
                    error = dict(field_rel_l2=relative(u, reference), velocity_rel_l2=relative(v, velocity_ref))
                    checked(max(error.values()) < 1e-8, f'{solver} transient field mismatch {error}')
                    # The full time history is in the per-run log.
                    raw['final'] = raw.pop('history')[-1]
                else:
                    if reference is None:
                        reference, obs_ref = u, obs
                    error = dict(field_rel_l2=relative(u,reference),
                                 field_max_abs=float(np.max(np.linalg.norm(u-reference,axis=1))),
                                 energy_rel=relative(obs['energy'],obs_ref['energy']),
                                 reaction_rel=relative(obs['reaction'],obs_ref['reaction']),
                                 reported_reaction_rel=relative(raw['reaction'],obs_ref['reaction']))
                    if 'energy' in raw:
                        checked(relative(raw['energy'],obs['energy']) < 1e-8, 'reported energy mismatch')
                    error['boundary_max_abs'] = float(np.max(np.abs(u[fixed]-prescribed)))
                    error['free_field_rel_l2'] = relative(u[~fixed],reference[~fixed])
                    if case=='twist':
                        error['torque_rel'] = relative(obs['torque_x'],obs_ref['torque_x'])
                    # The CalculiX .dat field is rounded to seven significant digits.
                    residual_limit = 2e-5 if solver.startswith('calculix') else 1.02*args.tol*MU/n+1e-13
                    checked(obs['free_residual'] <= residual_limit, f'{solver} free equilibrium residual too large')
                    checked(error['boundary_max_abs'] < (8e-8 if solver.startswith('calculix') else 1e-12),
                            f'{solver} prescribed displacement mismatch')
                    limit = {'ngsolve':2e-6,'calculix':2e-5}.get(solver.split('-')[0],2e-9)
                    checked(error['field_rel_l2'] < limit and error['free_field_rel_l2'] < limit and
                            error['field_max_abs'] < limit*max(np.linalg.norm(reference, axis=1)) and
                            error.get('torque_rel',0.) < 5*limit and error['energy_rel'] < limit and
                            max(error['reaction_rel'],error['reported_reaction_rel']) < 5*limit,
                            f'{solver} accuracy gate failed: {error}')
                sample = dict(solver=solver, repeat=rep+1, wall_s=wall, output=raw, independently_integrated=obs, error=error)
                data['samples'].append(sample)
                tmp = output.with_suffix('.tmp')
                tmp.write_text(json.dumps(result,indent=2)+'\n')
                tmp.replace(output)
                print(f'{case} n={n} {solver} {rep+1}/{args.repeats}  {wall:.3f} s  field {error["field_rel_l2"]:.2e}',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,default=ROOT/'target/release/fast-fea')
    p.add_argument('--ccx',default='ccx')
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--cpus',help='comma-separated logical CPUs for inherited affinity')
    p.add_argument('--analysis',choices=['static','transient'],default='static')
    p.add_argument('--cases',help='comma-separated load cases')
    p.add_argument('--solvers',help='comma-separated solvers with cpu first')
    p.add_argument('--n',type=int,help='override both standard mesh sizes')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--steps',type=int,help='load increments (static 2) or time steps (transient 256)')
    p.add_argument('--tol',type=float,default=1e-11,
                   help='nonlinear tolerance for the Rust and NGSolve comparison solves')
    p.add_argument('--out',type=Path,default=ROOT/'runs/results.json')
    p.add_argument('--work',type=Path,default=ROOT/'runs/benchmark')
    run(p.parse_args())
