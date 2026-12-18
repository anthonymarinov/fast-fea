#!/usr/bin/env python3
"""Summarize a full run or check its median wall times against a previous run."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


def grouped(report, case):
    groups = defaultdict(list)
    for sample in report['cases'][case]['samples']:
        if not math.isfinite(sample['wall_s']) or sample['wall_s'] <= 0:
            raise ValueError(f'invalid wall time in {case}')
        groups[sample['solver']].append(sample)
    expected = report.get('solvers', ['cpu', 'cuda', 'ngsolve', 'calculix', 'cpu1'])
    if set(groups) != set(expected):
        raise ValueError(f'{case} is missing solver results')
    for name, runs in groups.items():
        if sorted(r['repeat'] for r in runs) != list(range(1, report['repeats']+1)):
            raise ValueError(f'incomplete repetitions for {case}/{name}')
    return groups


def compatible(run, base):
    if run.get('analysis', 'static') != base.get('analysis', 'static'):
        raise ValueError('incompatible analysis')
    for key in ['threads', 'increments', 'tol', 'mu', 'bulk']:
        if run[key] != base[key]:
            raise ValueError(f'incompatible {key}')
    for key in ['cpu', 'gpu', 'affinity']:
        if run['host'][key] != base['host'][key]:
            raise ValueError(f'incompatible host {key}')
    if run['cases'].keys() != base['cases'].keys():
        raise ValueError('case sets differ')
    for name, case in run['cases'].items():
        if any(case[k] != base['cases'][name][k] for k in ['n', 'load', 'elements', 'dofs']):
            raise ValueError(f'incompatible case {name}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--max-slowdown', type=float, help='fail if median wall time grows by more than this fraction')
    args = p.parse_args()
    if args.max_slowdown is not None and (not args.baseline or not (args.max_slowdown >= 0)):
        p.error('--max-slowdown needs a baseline and a nonnegative fraction')
    run = json.loads(args.run.read_text())
    base = json.loads(args.baseline.read_text()) if args.baseline else None
    if base:
        compatible(run, base)
    if set(run.get('case_order', run['cases'])) != run['cases'].keys():
        raise ValueError('incomplete case set')
    failed = False
    for name, case in run['cases'].items():
        print(f'\n{name}   {case["elements"]:,} elements   {case["dofs"]:,} DOFs')
        groups = grouped(run, name)
        previous = grouped(base, name) if base else {}
        if base and groups.keys() != previous.keys():
            raise ValueError('solver sets differ')
        print('solver         wall median [min, max] s         solve median s    max rel field L2    change')
        for solver, samples in groups.items():
            walls = [s['wall_s'] for s in samples]
            solves = [s['output']['solve_s'] for s in samples if 'solve_s' in s['output']]
            solve = f'{median(solves):.3f}' if solves else '—'
            error = max(s['error']['field_rel_l2'] for s in samples)
            change = ''
            if base:
                delta = median(walls)/median(s['wall_s'] for s in previous[solver])-1
                change = f'{delta:+.1%}'
                failed |= args.max_slowdown is not None and delta > args.max_slowdown
            print(f'{solver:<13} {median(walls):8.3f} [{min(walls):7.3f}, {max(walls):7.3f}]'
                  f' {solve:>13} {error:19.2e} {change:>9}')
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
