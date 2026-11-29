#!/usr/bin/env python3
# The multi-objective results of Ganci & Correia (2026), scored again. The paper's
# hypervolume took its reference point from each front it scored - the front's own
# maximum, times 1.01 - so a worse and wider front was given a larger box and a
# larger value. Here every front is scored in the space the true front normalises
# to [0, 1], against the point Ishibuchi et al. (GECCO 2017) suggest, (r, ..., r)
# with r = 1 + 1/(n - 1) for n solutions, n the population; 1.1 and 1.5 are scored
# as well, and IGD with them. The archives are the paper's own.

import argparse
import csv
import pathlib
import pickle
import re
import sys

import numpy as np
from scipy.stats import false_discovery_control, wilcoxon

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from deapsleep.src.metrics.mo_metrics import hypervolume, igd  # noqa: E402
from utils.utils import ref_front  # noqa: E402

#: The paper's population, and the reference points in the normalised space.
POP = 200
REFS = {'hv': 1 + 1 / (POP - 1), 'hv_1.1': 1.1, 'hv_1.5': 1.5}
#: Each metric, and whether larger is better.
METRICS = {**{k: True for k in REFS}, 'igd': False}

RUN_COLUMNS = ('problem', 'dim', 'config', 'method', 'run', *METRICS)
SUMMARY_COLUMNS = ('problem', 'dim', 'config', 'method', *METRICS, 'paper_hv', 'paper_igd',
                   *(f'p_{m}' for m in METRICS), *(f'verdict_{m}' for m in METRICS))

#: The paper's folder names, i_<ri>[_p_<rp>[_pe_<rpe>]] and p_<rp>, as its methods.
FOLDER_RE = re.compile(r'^(?:i_(?P<i>[\d.]+))?_?(?:p_(?P<p>[\d.]+))?_?(?:pe_(?P<pe>[\d.]+))?$')
#: The re-evaluation's folders, ga_<variant>_D<n>, as cells/paper.py names them.
CAMPAIGN_RE = re.compile(r'^ga_(?P<variant>.+)_D(?P<dim>\d+)$')

def method_of(config: str) -> str:
    '''The paper's method a results folder holds.'''
    if config == 'baseline':
        return 'base'
    if '-' in config:
        return config.split('-')[0]
    m = FOLDER_RE.match(config)
    if not m:
        return 'unknown'
    return {(True, False, False): 'idrop', (False, True, False): 'pdrop',
            (True, True, False): 'ipdrop1', (True, False, True): 'ipdrop2',
            (True, True, True): 'ipdrop3'}.get(
                (bool(m['i']), bool(m['p']), bool(m['pe'])), 'unknown')

def paper_medians(cell: pathlib.Path):
    '''The hypervolume and IGD medians the paper reported for a folder, read by row name.'''
    baseline = cell.name == 'baseline'
    for path in ([cell / 'summary.txt'] if not baseline
                 else sorted(cell.parent.glob('*/summary.txt'))[:1]):
        if not path.exists():
            continue
        rows = [[c.strip() for c in ln.strip('|').split('|')]
                for ln in path.read_text(encoding='utf-8').splitlines()
                if ln.startswith('|') and not ln.startswith('|=')]
        head = rows[0]
        for row in rows[1:]:
            if (row[0] == 'Baseline') == baseline:
                return float(row[head.index('Hypervolume')]), float(row[head.index('IGD')])
    return None, None

def normalised_hv(F: np.ndarray, front: np.ndarray) -> dict:
    '''The hypervolume against each reference point, the true front's ideal and nadir at 0 and 1.'''
    ideal, nadir = front.min(axis=0), front.max(axis=0)
    N = (F - ideal) / (nadir - ideal)
    return {k: hypervolume(N, ref_point=np.full(N.shape[1], r)) for k, r in REFS.items()}

def scores(cell: pathlib.Path, front: np.ndarray):
    '''Every metric, for every run of a folder.'''
    with open(cell / 'hof.pkl', 'rb') as f:
        archives = pickle.load(f)['best']
    out = []
    for run, archive in enumerate(archives):
        F = np.array([ind.fitness.values for ind in archive], float)
        out.append(dict(run=run, **normalised_hv(F, front), igd=igd(F, front)))
    return out

def cells(root: pathlib.Path):
    '''Every folder holding an archive, as problem, size, configuration and path, in either layout.'''
    for size in sorted(root.glob('multi_*v')):
        dim = int(re.search(r'(\d+)v$', size.name).group(1))
        for cell in sorted(size.glob('*/*/hof.pkl')):
            yield cell.parent.parent.name, dim, cell.parent.name, cell.parent
    for cell in sorted(root.glob('zdt*/ga_*_D*/hof.pkl')):
        m = CAMPAIGN_RE.match(cell.parent.name)
        if m:
            config = 'baseline' if m['variant'] == 'base' else m['variant']
            yield cell.parent.parent.name, int(m['dim']), config, cell.parent

def runs(root: pathlib.Path):
    '''One row per run of every folder, of every problem and size.'''
    fronts = {}
    for problem, dim, config, cell in cells(root):
        if problem not in fronts:
            with open(cell / 'problem_instance.pkl', 'rb') as f:
                fronts[problem] = ref_front(pickle.load(f))
        for s in scores(cell, fronts[problem]):
            yield dict(problem=problem, dim=dim, config=config, method=method_of(config), **s)

def verdict(p: float, method: float, base: float, larger_is_better: bool) -> str:
    if not np.isfinite(p) or p > 0.05 or method == base:
        return 'tie'
    return 'win' if (method > base) == larger_is_better else 'loss'

def summary(rows: list, root: pathlib.Path) -> list:
    '''Medians per folder, the paper's beside them, and the paper's test: paired Wilcoxon, BH.'''
    by = {}
    for r in rows:
        by.setdefault((r['problem'], r['dim'], r['config']), []).append(r)
    out = []
    for (problem, dim) in sorted({k[:2] for k in by}):
        base = sorted(by[(problem, dim, 'baseline')], key=lambda r: r['run'])
        block = []
        for (pr, d, config), cell in sorted(by.items()):
            if (pr, d) != (problem, dim):
                continue
            cell = sorted(cell, key=lambda r: r['run'])
            row = dict(problem=problem, dim=dim, config=config, method=cell[0]['method'])
            for metric in METRICS:
                a = np.array([r[metric] for r in cell])
                b = np.array([r[metric] for r in base])
                row[metric] = float(np.median(a))
                n = min(a.size, b.size)
                row[f'p_{metric}'] = (wilcoxon(a[:n], b[:n]).pvalue
                                      if config != 'baseline' and np.any(a[:n] != b[:n])
                                      else np.nan)
            row['paper_hv'], row['paper_igd'] = paper_medians(
                root / f'multi_{dim}v' / problem / config)
            block.append(row)
        for metric, larger in METRICS.items():
            tested = [r for r in block if np.isfinite(r[f'p_{metric}'])]
            if tested:
                adjusted = false_discovery_control([r[f'p_{metric}'] for r in tested])
                for r, p in zip(tested, adjusted):
                    r[f'p_{metric}'] = float(p)
            base_median = next(r[metric] for r in block if r['config'] == 'baseline')
            for r in block:
                r[f'verdict_{metric}'] = verdict(r[f'p_{metric}'], r[metric], base_median, larger)
        out += block
    return out

def write(path: pathlib.Path, columns, rows) -> None:
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', required=True,
                    help="the paper archive's multi_10v and multi_40v, or a re-evaluation's results")
    ap.add_argument('--out', default=str(HERE / 'tables'))
    args = ap.parse_args()

    root = pathlib.Path(args.results).expanduser()
    out = pathlib.Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows = list(runs(root))
    write(out / 'paper_hv_runs.csv', RUN_COLUMNS, rows)
    table = summary(rows, root)
    write(out / 'paper_hv.csv', SUMMARY_COLUMNS, table)
    print(f'{len(rows)} runs, {len(table)} folders -> {out / "paper_hv.csv"}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
