#!/usr/bin/env python3
# The runs themselves, cut down to what a figure draws: the error against the
# evaluations spent, and one front per method on the multi-objective problems - of
# the campaign, or with --paper of the re-evaluation of Ganci & Correia (2026). It
# reads the pickles where they are, so it runs on the cluster.

import argparse
import csv
import pathlib
import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from analysis.reading import VERSION_RE  # noqa: E402
from cells.design import METHODS, MULTI, N_OBJ  # noqa: E402
from cells.paper import PAPER_MULTI, PAPER_SINGLE, SHIFTED, folder_of  # noqa: E402
from utils.utils import ref_front  # noqa: E402

#: Points on the evaluation axis, and on a drawn front.
GRID = 100
FRONT_POINTS = 400
#: CEC2017 counts an error under 1e-8 as zero; a log axis cannot.
FLOOR = 1e-8

TRACE_COLUMNS = ('problem', 'func', 'dim', 'host', 'method', 'evals', 'median', 'q1', 'q3')
FRONT_COLUMNS = ('problem', 'dim', 'method', 'run', 'igd', 'f1', 'f2', 'f3')

def load(cell: pathlib.Path, name: str):
    with open(cell / name, 'rb') as f:
        return pickle.load(f)

def best_so_far(logbook, grid: np.ndarray) -> np.ndarray:
    '''The best value one run had reached at each point of the grid.'''
    spent = np.asarray(logbook.select('nevals'), float)
    best = np.minimum.accumulate([float(np.ravel(v)[0]) for v in logbook.select('min')])
    at = np.searchsorted(spent, grid, side='right') - 1
    return np.where(at >= 0, best[np.clip(at, 0, None)], np.nan)

def trajectory(loglist, f_star: float) -> dict:
    '''Median and quartiles of the error over the runs, on a common grid of evaluations.'''
    start = min(float(lg.select('nevals')[0]) for lg in loglist)
    budget = max(float(lg.select('nevals')[-1]) for lg in loglist)
    grid = np.linspace(start, budget, GRID)
    err = np.array([best_so_far(lg, grid) for lg in loglist]) - f_star
    err = np.maximum(err, FLOOR)
    q1, med, q3 = np.nanpercentile(err, [25, 50, 75], axis=0)
    return dict(evals=grid, median=med, q1=q1, q3=q3)

def optimum(problem) -> float:
    '''The value the error is measured from: the problem's f*, or the optimum pymoo knows.'''
    f_star = getattr(problem, 'f_star', None)
    if f_star is None:
        try:
            f_star = float(np.min(problem.pareto_front()))
        except Exception:
            f_star = 0.0
    return float(f_star)

def trace_rows(root: pathlib.Path, folders=('cec2017',), methods=METHODS):
    '''One line per point of every single-objective cell in the folders, of the methods named.'''
    for folder in folders:
        for cell in sorted((root / folder).glob('*/log_list.pkl')):
            cell = cell.parent
            m = VERSION_RE.match(cell.name)
            if not (m and m['d'] and not m['rate']
                    and (methods is None or m['met'] in methods)):
                continue
            t = trajectory(load(cell, 'log_list.pkl'),
                           optimum(load(cell, 'problem_instance.pkl')))
            for i in range(GRID):
                yield dict(problem=folder, func=int(m['f']) if m['f'] else '',
                           dim=int(m['d']), host=m['host'], method=m['met'],
                           evals=t['evals'][i], median=t['median'][i], q1=t['q1'][i],
                           q3=t['q3'][i])

def igd(points: np.ndarray, ref: np.ndarray) -> float:
    '''Mean distance from each point of the reference front to the nearest point found.'''
    return float(cKDTree(points).query(ref)[0].mean())

def thin(points: np.ndarray, n: int = FRONT_POINTS) -> np.ndarray:
    '''At most n points, spread along the first objective.'''
    points = points[np.argsort(points[:, 0])]
    if len(points) <= n:
        return points
    return points[np.linspace(0, len(points) - 1, n).astype(int)]

def front_rows(root: pathlib.Path, problems=tuple(p for p in MULTI if N_OBJ[p] <= 3)):
    '''The median-IGD feasible front of every method, and the reference, per problem and size.'''
    for prob in problems:
        refs = {}
        for cell in sorted((root / prob).glob('ga_*/hof.pkl')):
            cell = cell.parent
            m = VERSION_RE.match(cell.name)
            if not m:
                continue
            dim = m['d'] or ''
            if dim not in refs:
                refs[dim] = ref_front(load(cell, 'problem_instance.pkl'))
                if refs[dim] is None:
                    continue
                for p in thin(refs[dim]):
                    yield dict(problem=prob, dim=dim, method='reference', run='', igd='',
                               **{f'f{k + 1}': v for k, v in enumerate(p)})
            ref = refs[dim]
            if ref is None:
                continue
            fronts = [(run, np.array([i.fitness.values for i in a], float))
                      for run, a in enumerate(load(cell, 'hof.pkl')['best'])
                      if len(a) and all(getattr(i, 'violation', 0.0) <= 0.0 for i in a)]
            if not fronts:
                continue
            scores = [igd(F, ref) for _, F in fronts]
            pick = int(np.argsort(scores)[len(scores) // 2])
            run, F = fronts[pick]
            for p in thin(F):
                yield dict(problem=prob, dim=dim, method=m['met'], run=run, igd=scores[pick],
                           **{f'f{k + 1}': v for k, v in enumerate(p)})

def write(path: pathlib.Path, columns, rows) -> int:
    n = 0
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            n += 1
    return n

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='~/deapsleep2-results')
    ap.add_argument('--out', default=str(HERE / 'tables'))
    ap.add_argument('--paper', action='store_true',
                    help="the re-evaluation's problems and every method in them")
    args = ap.parse_args()

    root = pathlib.Path(args.results).expanduser()
    out = pathlib.Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    traces = (trace_rows(root, [folder_of('single', p) for p in PAPER_SINGLE + SHIFTED], None)
              if args.paper else trace_rows(root))
    n = write(out / 'traces.csv', TRACE_COLUMNS, traces)
    print(f'{n // GRID} trajectories -> {out / "traces.csv"}')
    fronts = front_rows(root, PAPER_MULTI) if args.paper else front_rows(root)
    n = write(out / 'fronts.csv', FRONT_COLUMNS, fronts)
    print(f'{n} front points -> {out / "fronts.csv"}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
