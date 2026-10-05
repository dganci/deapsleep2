#!/usr/bin/env python3

import argparse
import pathlib
import sys
import time
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE)) 

from reference.runners import (  # noqa: E402
    DE_OPTIONS, cec2017_problem, errors_against, population, run_cmaes, run_de,
    _cma_can_take_bounds, _de_options_are_honoured, _minion,
    _minionpy_is_installed,
)
from reference.rde import runner as _rde  # noqa: E402
from reference.schedule import (  # noqa: E402
    RECYCLE_AFTER, RECYCLE_AFTER_SCALED, announce, tasks_per_worker,
)

__all__ = ['DE_OPTIONS', 'RECYCLE_AFTER', 'RECYCLE_AFTER_SCALED', 'announce',
           'cec2017_problem', 'errors_against', 'main', 'population',
           'run_cmaes', 'run_de', 'tasks_per_worker', 'values_of']
from utils.utils import protocol_budget  # noqa: E402

EXCLUDED = (2,)

def _one(job):
    '''One run, with its own problem: a worker process owns the suite's global state.'''
    host, func_num, dim, budget, seed = job
    return float(RUNNERS[host][0](cec2017_problem(func_num, dim), dim, budget, seed))

def values_of(host, func_num, dim, budget, seeds, jobs, per_worker=None):
    '''Every run of one cell, in processes that are replaced as they fill up.'''
    from campaign.workers import in_workers

    tasks = [(host, func_num, dim, budget, s) for s in seeds]
    return in_workers(_one, tasks, jobs,
                      per_worker or tasks_per_worker(budget, dim))

RUNNERS = {
    'lshade': (_minion('LSHADE'),
               'L-SHADE: Tanabe & Fukunaga (CEC 2014), through minionpy, which '
               'implements it independently in C++',
               'an INDEPENDENT implementation, not the authors\' own'),
    'lsrtde': (_minion('LSRTDE'),
               'L-SRTDE: Stanovov & Semenkin (CEC 2024), through minionpy, which '
               'implements it independently in C++',
               'an INDEPENDENT implementation, not the authors\' own'),
    'nlshade-rsp': (_minion('NLSHADE_RSP'),
                    'NL-SHADE-RSP: Stanovov et al. (CEC 2021), through minionpy, which '
                    'implements it independently in C++',
                    'an INDEPENDENT implementation, not the authors\' own'),
    'rdex': (_rde('rdex'),
             "RDEx: Tao et al. (CEC 2025 rank 1 U-score series), the authors' own RDEx.cpp, "
             'compiled here', "the authors' own implementation"),
    'rde26': (_rde('rde26'),
              "RDE26: Tao et al. (CEC 2026 winner), the authors' own rdex_sop.cpp, "
              'compiled here. Its entry point passes N = 435 whatever the '
              'dimension, so this is comparable at D = 30 only',
              "the authors' own implementation"),
    'cmaes': (run_cmaes,
              "CMA-ES: N. Hansen, pycma - the author's own implementation",
              'the author\'s own implementation'),
    'de': (run_de,
           "DE/rand/1/bin: minionpy's C++ with mutation_strategy='rand1bin', "
           "F=0.5, CR=0.9 and the campaign's population (scipy's own DE agrees "
           'to within run-to-run noise and is 16-34x slower)',
           'an INDEPENDENT implementation of a textbook algorithm - nobody\'s '
           'code is authoritative for DE/rand/1/bin, so this is weaker evidence '
           'than the entries above'),
}

NO_REFERENCE = {
    'ga': (
        'The GA is not a published algorithm. Here we use the following configuration: one-point '
        'crossover, Gaussian mutation, tournament selection of size 2 and mu+lambda replacement.'
        ),
}

PROVENANCE = '''\
# {host} on {suite}, error f(x) - f* over {runs} independent runs at 10000 x D,
# at D = {dims}.
#
# NOT A PUBLISHED TABLE. Produced by campaign/make_reference.py on {when}, by
# running someone else's implementation of the algorithm over the competition's
# own C++ functions:
#
#     {credit}
#
# Standing of this evidence: {standing}.
#
# Only the harness is this repository's - the functions are the competition's
# and the optimiser is the one named above. Cite it as a check against that
# implementation under the competition protocol, not as a comparison with
# published results.
#
# {caveat}
'''

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', required=True,
                    help='the algorithm, as this repo names it')
    ap.add_argument('--suite', default='cec2017', choices=['cec2017'])
    ap.add_argument('--dims', type=int, nargs='+', default=[10, 30, 50, 100])
    ap.add_argument('--funcs', type=int, nargs='+', default=None,
                    help='default: every function of the suite except F2')
    ap.add_argument('--runs', type=int, default=51)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--jobs', type=int, default=1,
                    help='runs at a time, one process each. The optimisers are '
                         'single-threaded, so up to the number of cores is safe; '
                         'memory is what limits it, since each worker holds a run '
                         'of its own')
    ap.add_argument('--out', default=None)
    ap.add_argument('--force', action='store_true',
                    help='replace an existing reference instead of refusing')
    args = ap.parse_args()

    if args.host in NO_REFERENCE:
        raise SystemExit(f'No reference is possible for {args.host!r}.\n\n'
                         + NO_REFERENCE[args.host])
    if args.host not in RUNNERS:
        raise SystemExit(
            f'Unknown host {args.host!r}. This can produce a reference for: '
            f'{", ".join(sorted(RUNNERS))}. '
            f'No reference exists for: {", ".join(sorted(NO_REFERENCE))}.')

    runner, credit, standing = RUNNERS[args.host]
    if args.host in ('lshade', 'lsrtde', 'nlshade-rsp', 'de'):
        _minionpy_is_installed(args.host)
    if args.host in ('rdex', 'rde26'):
        from reference.rde import build
        build(args.host)
    if args.host == 'de':
        _de_options_are_honoured()
    if args.host == 'cmaes':
        _cma_can_take_bounds()
    funcs = args.funcs or [n for n in range(1, 31) if n not in EXCLUDED]

    missing = {}
    for dim in args.dims:
        for func_num in funcs:
            try:
                cec2017_problem(func_num, dim)
            except FileNotFoundError:
                missing.setdefault(dim, []).append(func_num)
    if missing:
        where = ', '.join(f'D={d} (F{", F".join(str(f) for f in fs[:4])}'
                          + (', ...' if len(fs) > 4 else '')
                          + f'; {len(fs)} of {len(funcs)})'
                          for d, fs in sorted(missing.items()))
        raise SystemExit(
            f'No CEC2017 data for {where}. Nothing has been run.\n'
            f'  python -c "from deapsleep.src.problems.cec2017 import fetch_data; '
            f'fetch_data(dims={tuple(sorted(missing))})"\n'
            f'  or import your copy of the organisers\' archive:\n'
            f'  python -c "from deapsleep.src.problems.cec2017 import import_data; '
            f'import_data(\'~/CEC2017-BoundContrained\')"')

    out = pathlib.Path(args.out) if args.out else \
        HERE / 'references' / f'{args.host}_{args.suite}.csv'
    partial = args.runs < 51 or bool(args.funcs)
    if partial and out.parent.resolve() == (HERE / 'references').resolve():
        raise SystemExit(
            f'{args.runs} runs'
            + (f' and only functions {args.funcs}' if args.funcs else '')
            + f' is below the protocol, so this is a smoke test and must '
            f'not go into {HERE / "references"}.\n'
            f'  --out /tmp/{args.host}_smoke.csv, or drop --runs/--funcs.')
    if out.exists() and not args.force:
        head = out.read_text(encoding='utf-8')[:400]
        kind = ('a published table' if 'NOT A PUBLISHED TABLE' not in head
                else 'an earlier run of this script')
        raise SystemExit(
            f'{out} already exists, and it is {kind}. Nothing has been run.\n'
            f'  Give this one a name of its own, so both are kept:\n'
            f'    --out {out.parent / f"{args.host}_{args.suite}_authorcode.csv"}\n'
            f'  or pass --force to replace it.')

    announce(args.host, args.dims, funcs, args.runs, args.jobs)

    rows = []
    started = time.time()
    for dim in args.dims:
        budget = protocol_budget(dim)
        for func_num in funcs:
            problem = cec2017_problem(func_num, dim)
            seeds = [args.seed + r for r in range(args.runs)]
            values = values_of(args.host, func_num, dim, budget, seeds, args.jobs)
            errors = errors_against(values, problem.f_star)
            e = np.asarray(errors, float)
            rows.append({'dim': dim, 'func': func_num,
                         'best': e.min(), 'worst': e.max(),
                         'median': float(np.median(e)), 'mean': e.mean(),
                         'std': e.std(ddof=0)})
            print(f'  D={dim:<4} F{func_num:<3} median {np.median(e):.6g}  '
                  f'({time.time() - started:.0f}s)', flush=True)

    table = pd.DataFrame(rows).sort_values(['dim', 'func'])
    out.parent.mkdir(parents=True, exist_ok=True)

    caveat = 'Full protocol.' if args.runs >= 51 and not args.funcs else (
        f'PARTIAL: {args.runs} runs'
        + ('' if not args.funcs else f', functions {args.funcs}')
        + ' - below the protocol, so this is a smoke test and not a reference.')
    header = PROVENANCE.format(
        host=args.host, suite=args.suite, runs=args.runs, credit=credit,
        standing=standing, when=time.strftime('%Y-%m-%d'), caveat=caveat,
        dims=', '.join(str(d) for d in args.dims))
    with out.open('w', encoding='utf-8', newline='') as fh:
        fh.write(header)
        table.to_csv(fh, index=False)
    print(f'\n{out}   ({len(table)} rows, {time.time() - started:.0f}s)')
    return 0

if __name__ == '__main__':
    sys.exit(main())