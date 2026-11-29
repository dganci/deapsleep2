#!/usr/bin/env python3
# The 0/1 vector the "substitute" strategy fills a dropped variable with, read off
# the preparation scan alone: one scan per run, and not a single generation.

import argparse
import csv
import pathlib
import random
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from cells.seeds import instance_key  # noqa: E402
from deapsleep.src.dropout import IndividualDropout  # noqa: E402
from deapsleep.src.tester import _build_problem  # noqa: E402
from run_local import MANIFEST, read_manifest  # noqa: E402
from utils.utils import apply_overrides, load_internal, parse_extra_args  # noqa: E402

COLUMNS = ('problem', 'folder', 'func', 'n_var', 'configured', 'run', 'seed',
           'ones', 'vector')

#: The mechanisms that score a point with variables dropped, which is what runs the scan.
SCANNING = ('idrop', 'm1')

def instances(phases, manifest_dir=None):
    '''Every problem instance the phases run, once: the scan does not depend on the host.'''
    seen = {}
    for phase in phases:
        for row in read_manifest(phase, manifest_dir):
            problem, folder, _version, _host, mech, runs, _budget, seed, extra = row[1:10]
            extra = '' if extra == '-' else extra
            mech = '' if mech == '-' else mech
            key = instance_key(folder, extra)
            entry = seen.setdefault(key, dict(
                problem=problem, folder=folder, func=key[1], dim=key[2],
                variants=[], runs=int(runs), seed=int(seed)))
            variant = (tuple(m for m in mech.split(',') if m), extra)
            if variant not in entry['variants']:
                entry['variants'].append(variant)
    return [seen[k] for k in sorted(seen)]

def resolved(problem, mech, extra):
    '''One cell's configuration, layers and command-line overrides both.'''
    params = load_internal(problem, mechanisms=list(mech))
    overrides = parse_extra_args(extra.split())
    if overrides:
        apply_overrides(params, overrides)
    return params

def prepared(entry):
    '''The problem the scan runs on, the draws, and every strategy the campaign asks here.'''
    first = resolved(entry['problem'], *entry['variants'][0])
    evolparams = first['base']['evolparams']
    # only the cells that drop variables fill them; and the estimator phase runs
    # three strategies on one instance, so one cell is not an answer
    configured = sorted({resolved(entry['problem'], mech, extra)['base']['evolparams']
                         .get('indD_strg', 'substitute')
                         for mech, extra in entry['variants']
                         if any(m in SCANNING for m in mech)})
    if evolparams.get('is_permutation'):
        return None, None, configured
    problem, draws = _build_problem(first['problem'], first.get('n_var'),
                                    first.get('additional', {}),
                                    first.get('optimum'), dict(evolparams))
    return problem, draws, configured

def vectors(entry, runs=None):
    '''One substitution vector per run, each from a point drawn as that run draws its own.'''
    problem, draws, configured = prepared(entry)
    configured = '|'.join(configured)
    if problem is None:
        return configured, []
    out = []
    for run in range(runs if runs is not None else entry['runs']):
        seed = entry['seed'] + run
        random.seed(seed)
        np.random.seed(seed)
        x = np.asarray([gen(lo, hi) for _, gen, lo, hi in draws])
        wrapped = IndividualDropout(problem, strg='substitute', ipw=False)
        out.append((run, seed, wrapped.substitution_vector(x)))
    return configured, out

def rows(phases, manifest_dir=None, runs=None, report=None):
    '''The table, one line per run of every instance the phases name.'''
    for entry in instances(phases, manifest_dir):
        configured, found = vectors(entry, runs)
        if report:
            report(entry, configured, found)
        for run, seed, vector in found:
            yield dict(problem=entry['problem'], folder=entry['folder'],
                       func=entry['func'], n_var=int(vector.size),
                       configured=configured, run=run, seed=seed,
                       ones=int(vector.sum()),
                       vector=''.join(str(int(b)) for b in vector))

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phase', action='append', dest='phases', metavar='PHASE',
                    help='repeatable; default: bound and estimator, where present')
    ap.add_argument('--manifest-dir', default=None, metavar='DIR')
    ap.add_argument('--runs', type=int, default=None,
                    help='fewer runs than the campaign does, for a quick look')
    ap.add_argument('--out', default=None,
                    help='default: campaign/tables/substitution.csv')
    args = ap.parse_args()

    held = pathlib.Path(args.manifest_dir) if args.manifest_dir else MANIFEST
    phases = args.phases or [p for p in ('bound', 'estimator')
                             if (held / f'{p}.tsv').exists()]
    out = pathlib.Path(args.out).expanduser() if args.out else HERE / 'tables/substitution.csv'
    out.parent.mkdir(parents=True, exist_ok=True)

    def report(entry, configured, found):
        name = f"{entry['folder']}{'_F' + entry['func'] if entry['func'] else ''}"
        if not found:
            print(f'  {name}: skipped, a permutation has nothing to substitute')
            return
        ones = sum(int(v.sum()) for _, _, v in found)
        total = sum(int(v.size) for _, _, v in found)
        print(f'  {name} D={entry["dim"] or len(found[0][2])}: '
              f'{ones}/{total} ones over {len(found)} runs, '
              f'campaign uses {configured}')

    print(f'scanning {", ".join(phases)} ...')
    written = list(rows(phases, args.manifest_dir, args.runs, report))
    if not written:
        print('no instance to scan: check --phase')
        return 1
    with out.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(written)
    ones = sum(r['ones'] for r in written)
    cells = sum(r['n_var'] for r in written)
    print(f'\n{len(written)} scans, {ones} of {cells} entries substitute 1 '
          f'({100.0 * ones / cells:.2f}%)\n-> {out}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
