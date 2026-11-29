#!/usr/bin/env python3
# The re-evaluation of Ganci & Correia (2026), one verdict per method, problem and
# size, under each configuration and budget: on a single-objective problem the
# paired Wilcoxon and A12 each comparison wrote in its summary, with the best and
# worst runs, their spread and the U-score beside them; on ZDT the hypervolume and
# IGD paper_hv.py scored on the cluster, and the spread each comparison tested;
# Benjamini-Hochberg over the methods of one problem at one size, as the paper
# corrects.

import argparse
import itertools
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cells.paper import CONFIGS, PROTOCOLS  # noqa: E402

COMBOS = tuple(f'{c}-{p}' for c, p in itertools.product(CONFIGS, PROTOCOLS))
#: Cells run again, with the BBOB offset kept out of the IPW correction, under this prefix.
RERUN = 'paper-results-fbias-'
CELL_RE = re.compile(r'^ga_(?P<variant>.+)_D(?P<dim>\d+)$')
P_RE = re.compile(r'p-value = (\S+)')
A12_RE = re.compile(r'A12 = (\S+)')
SPREAD_RE = re.compile(r'Wilcoxon signed-rank test - Diversity .*?p-value = (\S+)\s+'
                       r'Vargha-Delaney A12 = (\S+)', re.S)
#: A row of uscore.txt: version, trials, accuracy, speed, U-score, rank.
USCORE_RE = re.compile(
    r'^\|\s*([^|]*?\S)\s*\|\s*\d+\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|',
    re.M)
COLUMNS = ('combo', 'problem', 'dim', 'variant', 'metric', 'median', 'base_median',
           'p', 'a12', 'verdict', 'best', 'base_best', 'worst', 'base_worst', 'std',
           'base_std', 'uscore_first')

def a12(x: np.ndarray, y: np.ndarray) -> float:
    '''Vargha-Delaney: the chance a value of x is larger than one of y, ties counting half.'''
    return float(((x[:, None] > y).sum() + 0.5 * (x[:, None] == y).sum()) / (x.size * y.size))

def verdict(p: float, a: float) -> str:
    '''Win or loss for the method at 0.05, a12 above 0.5 favouring it; a tie otherwise.'''
    if not np.isfinite(p) or p > 0.05 or a == 0.5:
        return 'tie'
    return 'win' if a > 0.5 else 'loss'

def summaries(results: pathlib.Path, rerun: pathlib.Path, pattern: str) -> list:
    '''Every cell's summary, a cell run again in rerun taking the place of the original.'''
    found = {(s.parent.parent.name, s.parent.name): s for s in results.glob(pattern)}
    if rerun.is_dir():
        found.update({(s.parent.parent.name, s.parent.name): s for s in rerun.glob(pattern)})
    return [found[k] for k in sorted(found)]

def single(cells: list, combo: str):
    '''The single-objective comparisons, read off each cell's summary and table.'''
    for summary in cells:
        m = CELL_RE.match(summary.parent.name)
        table = summary.parent / 'cec_table.csv'
        if not m or m['variant'] == 'base' or not table.exists():
            continue
        text = summary.read_text(encoding='utf-8')
        t = pd.read_csv(table, index_col=0)
        base, method = t.loc['Baseline'], t.drop('Baseline').iloc[0]
        yield dict(combo=combo, problem=summary.parent.parent.name, dim=int(m['dim']),
                   variant=m['variant'], metric='error', median=float(method.Median),
                   base_median=float(base.Median), p=float(P_RE.search(text)[1]),
                   a12=float(A12_RE.search(text)[1]), best=float(method.Best),
                   base_best=float(base.Best), worst=float(method.Worst),
                   base_worst=float(base.Worst), std=float(method.Std),
                   base_std=float(base.Std), uscore_first=uscore_first(summary.parent))

def uscore_first(cell: pathlib.Path) -> bool:
    '''Whether the method, not the baseline, ranks first by U-score in a cell.'''
    rows = {name: (float(u), int(rank)) for name, u, rank in
            USCORE_RE.findall((cell / 'uscore.txt').read_text(encoding='utf-8'))}
    method = next(v for k, v in rows.items() if k != 'Baseline')
    return method[1] == 1 and method[0] > rows['Baseline'][0]

def spread(cells: list, combo: str):
    '''The spread of the ZDT fronts, from the test each comparison wrote in its summary.'''
    for summary in cells:
        m = CELL_RE.match(summary.parent.name)
        if not m or m['variant'] == 'base':
            continue
        p, a = SPREAD_RE.search(summary.read_text(encoding='utf-8')).groups()
        t = pd.read_csv(summary.parent / 'mo_table.csv', index_col=0)['Diversity']
        yield dict(combo=combo, problem=summary.parent.parent.name, dim=int(m['dim']),
                   variant=m['variant'], metric='spread',
                   median=float(t.drop('Baseline').iloc[0]),
                   base_median=float(t['Baseline']), p=float(p), a12=float(a))

def multi(tables: pathlib.Path, combo: str):
    '''The ZDT comparisons, of the hypervolume at Ishibuchi's point and of IGD.'''
    runs = pd.read_csv(tables / 'paper_hv_runs.csv')
    summary = pd.read_csv(tables / 'paper_hv.csv')
    for (problem, dim), block in runs.groupby(['problem', 'dim']):
        base = block[block.config == 'baseline'].sort_values('run')
        for config, cell in block[block.config != 'baseline'].groupby('config'):
            cell = cell.sort_values('run')
            row = summary[(summary.problem == problem) & (summary.dim == dim)
                          & (summary.config == config)].iloc[0]
            for metric, larger in (('hv', True), ('igd', False)):
                x, y = cell[metric].to_numpy(), base[metric].to_numpy()
                yield dict(combo=combo, problem=problem, dim=int(dim), variant=config,
                           metric=metric, median=float(np.median(x)),
                           base_median=float(np.median(y)), p=float(row[f'p_{metric}']),
                           a12=a12(x, y) if larger else a12(y, x))

def collect(results_root: pathlib.Path, tables_root: pathlib.Path) -> pd.DataFrame:
    '''Every verdict of every combination, the single-objective p-values corrected here.'''
    frames = []
    for combo in COMBOS:
        results = results_root / f'paper-results-{combo}'
        rerun = results_root / f'{RERUN}{combo}'
        so = pd.DataFrame(single(summaries(results, rerun, '*/ga_*_D*/summary.txt'), combo))
        sp = pd.DataFrame(spread(summaries(results, rerun, 'zdt*/ga_*_D*/summary.txt'), combo))
        for d in (so, sp):
            d['p'] = d.groupby(['problem', 'dim'])['p'].transform(false_discovery_control)
        mo = pd.DataFrame(multi(tables_root / f'tables-paper-{combo}', combo))
        frames += [so, sp, mo]
    out = pd.concat(frames, ignore_index=True)
    out['verdict'] = [verdict(p, a) for p, a in zip(out.p, out.a12)]
    return out.reindex(columns=list(COLUMNS))

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', required=True,
                    help='the folder holding paper-results-<config>-<protocol>, copied off the cluster')
    ap.add_argument('--tables', default=str(HERE),
                    help='the folder holding tables-paper-<config>-<protocol>')
    ap.add_argument('--out', default=str(HERE / 'tables' / 'paper_verdicts.csv'))
    args = ap.parse_args()
    table = collect(pathlib.Path(args.results).expanduser(), pathlib.Path(args.tables))
    table.to_csv(args.out, index=False)
    print(f'{len(table)} verdicts -> {args.out}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
