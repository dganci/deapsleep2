#!/usr/bin/env python3

import argparse
import pathlib
import sys
import time
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from campaign.validate_baselines import BAND_TOL, verdict_of  # noqa: E402
from scripts.baselines.references import (  # noqa: E402
    campaign_seed, kind_labels, no_reference, reference_for, reference_kind,
    reference_runs,
)
from scripts.baselines.cli import (  # noqa: E402
    common_arguments, draw,
)
from scripts.baselines.statistics import (  # noqa: E402
    acceptance, outside_by_chance, tally,
)
from scripts._hostrun import errors_of  # noqa: E402
from utils.paths import figures_dir, tables_dir  # noqa: E402, F401
from utils.utils import HOSTS  # noqa: E402

__all__ = ['acceptance', 'campaign_seed', 'check', 'no_reference',
           'outside_by_chance', 'reference_for', 'reference_kind',
           'reference_runs', 'kind_labels', 'tally',
           'verdict_of']

REFERENCES = ROOT / 'campaign/references'

def check(host, dim, runs, funcs, jobs, reference, seed, budget):
    '''Run the host, function by function, and place each median in the reference band.'''
    ref = pd.read_csv(reference, comment='#')
    kind = reference_kind(reference)
    long_name, short_name = kind_labels(kind)
    n_ref = reference_runs(reference)
    ref = ref[ref['dim'] == dim]
    if ref.empty:
        raise SystemExit(
            f'{reference.name} has no rows at D = {dim}; it covers '
            f'{sorted(set(pd.read_csv(reference, comment="#")["dim"]))}.')
    if funcs:
        ref = ref[ref['func'].isin(funcs)]
    rows, started = [], time.time()
    for _, row in ref.sort_values('func').iterrows():
        func_num = int(row['func'])
        base = campaign_seed(host, dim, func_num) if seed is None else seed
        base = seed if base is None else base
        seeds = [(base if base is not None else 20260101) + r for r in range(runs)]
        errors = np.asarray(errors_of(host, func_num, dim, budget, seeds, jobs), float)
        median = float(np.median(errors))
        best, worst = float(row['best']), float(row['worst'])
        rows.append(dict(host=reference.stem, suite='cec2017', dim=dim, func=func_num,
                         verdict=verdict_of(median, row), reached=median,
                         reached_best=float(errors.min()),
                         reached_worst=float(errors.max()),
                         runs=int(errors.size),
                         ref_best=best, ref_worst=worst,
                         ref_median=float(row['median']),
                         ref_runs=n_ref, ref_kind=kind))
        excess = (0.0 if best - BAND_TOL <= median <= worst + BAND_TOL else
                  min(abs(median - best), abs(median - worst)))
        scale = max(abs(best), abs(worst), abs(median), 1e-300)
        tail = f'  ({excess / scale:.1e} of the band edge)' if excess else ''
        print(f'  F{func_num:<3} here {median:14.8g}   {short_name} '
              f'{float(row["median"]):14.8g}'
              f'   [{best:.8g}, {worst:.8g}]'
              f'   {rows[-1]["verdict"]:9s} ({time.time() - started:.0f}s){tail}',
              flush=True)
    return pd.DataFrame(rows)

def hosts_and_budget(args) -> tuple:
    '''The hosts to check and the budget to give them.'''
    hosts = HOSTS if 'all' in args.host else tuple(args.host)
    unknown = [h for h in hosts if h not in HOSTS]
    if unknown:
        raise SystemExit(f'unknown host {", ".join(unknown)}. '
                         f'Choose from: {", ".join(HOSTS)}, or all.')
    if args.reference and len(hosts) > 1:
        raise SystemExit('--reference names one table, so it goes with one --host.')
    if args.out and len(hosts) > 1:
        raise SystemExit('--out names one file, so it goes with one --host.')

    budget = args.budget or 10_000 * args.dim
    if budget != 10_000 * args.dim:
        print(f'WARNING: {budget} evaluations is not the protocol\'s '
              f'{10_000 * args.dim}. The reference table was made at the protocol '
              f'budget, so the two sides are no longer the same experiment.')

    return hosts, budget

def check_each(args, hosts, budget) -> tuple:
    '''Run and place a host at a time, and write its table.'''
    summary, drawn, refused = [], [], []
    for host in hosts:
        reference = (pathlib.Path(args.reference).expanduser() if args.reference
                     else reference_for(host, args.dim))
        if not reference.exists():
            message = no_reference(host, args.dim, reference)
            if len(hosts) == 1:
                raise SystemExit(message)
            refused.append((host, message))
            continue

        print(f'\n{"=" * 72}\n{host} vs {reference.name} '
              f'({kind_labels(reference_kind(reference))[0]}): {args.runs} runs at '
              f'D = {args.dim}, {budget} evaluations each')
        table = check(host, args.dim, args.runs, args.funcs, args.jobs,
                      reference, args.seed, budget)
        print()
        print(acceptance(table, args.runs, reference_runs(reference)))

        dest = (pathlib.Path(args.out).expanduser() if args.out else
                tables_dir() / f'reference_check_{reference.stem}_quick.csv')
        dest.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(dest, index=False)
        print(f'\n-> {dest}')
        summary.append(dict(host=host, reference=reference.name, dim=args.dim,
                            runs=args.runs,
                            **tally(table, args.runs, reference_runs(reference))))
        drawn.append(table)

    for host, message in refused:
        print(f'\n{"=" * 72}\n{host}: no reference at D = {args.dim}')
        print('  ' + message.splitlines()[0])
        print(f'  the whole answer:  python3 scripts/quick_baseline_check.py '
              f'--host {host}')

    return summary, drawn

def report(args, summary) -> object:
    '''The line-per-host summary'''
    frame = pd.DataFrame(summary)
    out = tables_dir() / 'baselines.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    shown = ['host', 'reference', 'measured', 'inside', 'outside',
             'better_than_every_reference_run', 'worse_than_every_reference_run',
             'solved', 'missing', 'p_containment', 'above_reference_median',
             'decided', 'p_direction']
    print(f'\n{"=" * 72}\nEvery host against its reference, D = {args.dim}, '
          f'{args.runs} runs\n')
    short = {'better_than_every_reference_run': 'better',
             'worse_than_every_reference_run': 'worse',
             'above_reference_median': 'above_median'}
    print(frame[shown].rename(columns=short).to_string(
        index=False, float_format=lambda v: f'{v:.3g}'))
    print(f'\n-> {out}')
    off = frame[frame['p_direction'] < 0.05]
    if len(off):
        print(f'\n{len(off)} host(s) show a systematic offset: '
              f'{", ".join(off["host"])}. That is the line to read - a baseline '
              f'quietly worse everywhere stays inside every band.')
    if len(frame) > 1:
        print()
        print('The hosts are not independent of one another: the campaign '
              'pairs seeds by problem instance,')
        print('so on a given function all of them start from the same seeds. '
              'Read each row on its own -')
        print('combining these p-values would count one experiment five times.')

    return frame

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', required=True, nargs='+', metavar='HOST',
                    help="one or more of " + ', '.join(HOSTS) + ", or 'all' for "
                         'every host that has a reference at this dimension')
    ap.add_argument('--dim', type=int, default=10)
    ap.add_argument('--funcs', type=int, nargs='+', default=None)
    common_arguments(
        ap, runs=7,
        runs_help='a handful, not the protocol; the check is a sanity check')
    ap.add_argument('--reference', default=None,
                    help='one table, so it goes with one --host')
    args = ap.parse_args()

    hosts, budget = hosts_and_budget(args)
    summary, drawn = check_each(args, hosts, budget)
    if not summary:
        print('\nnothing was checked.')
        return 1

    report(args, summary)
    if args.figure:
        draw(drawn, args.format)
    return 0

if __name__ == '__main__':
    sys.exit(main())