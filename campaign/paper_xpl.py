#!/usr/bin/env python3
# XPL% (Morales-Castañeda et al., 2020) of the cells of the re-evaluation run with
# --log_div: each run against its own largest diversity, the median and quartiles
# over the runs on a grid of evaluations - a table small enough to copy off the
# cluster, where the logbooks stay. XPT% is its complement, 100 - XPL%.

import argparse
import csv
import pathlib
import pickle
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from deapsleep.src.metrics.exploration import xpl_xpt  # noqa: E402

GRID = 100
COLUMNS = ('problem', 'dim', 'variant', 'evals', 'xpl', 'xpl_q1', 'xpl_q3')
CELL_RE = re.compile(r'^ga_(?P<variant>.+)_D(?P<dim>\d+)$')

def curves(loglist, grid: np.ndarray) -> np.ndarray:
    '''XPL% of every run at each point of the grid of evaluations.'''
    out = []
    for lg in loglist:
        spent = np.asarray(lg.select('nevals'), float)
        xpl, _ = xpl_xpt(lg.select('div'))
        out.append(xpl[np.clip(np.searchsorted(spent, grid, side='right') - 1, 0, None)])
    return np.array(out)

def rows(root: pathlib.Path):
    '''The median and quartiles of XPL% of every cell that logged its diversity.'''
    for path in sorted(root.glob('*/ga_*_D*/log_list.pkl')):
        m = CELL_RE.match(path.parent.name)
        with open(path, 'rb') as f:
            loglist = pickle.load(f)
        if not m or 'div' not in loglist[0][0]:
            continue
        grid = np.linspace(min(lg[0]['nevals'] for lg in loglist),
                           min(lg[-1]['nevals'] for lg in loglist), GRID)
        q1, med, q3 = np.percentile(curves(loglist, grid), [25, 50, 75], axis=0)
        for e, a, b, c in zip(grid, med, q1, q3):
            yield dict(problem=path.parent.parent.name, dim=int(m['dim']),
                       variant=m['variant'], evals=e, xpl=a, xpl_q1=b, xpl_q3=c)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', required=True, help='the results folder of the cells')
    ap.add_argument('--out', default=str(HERE / 'tables' / 'paper_xpl.csv'))
    args = ap.parse_args()
    table = list(rows(pathlib.Path(args.results).expanduser()))
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(table)
    print(f'{len(table) // GRID} curves -> {args.out}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
