#!/usr/bin/env python3
import argparse
import random
import sys
import time
import warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')
from deapsleep.src.core import Initializer, EVOLVERS, POPSIZE, popsize  # noqa: E402
from deapsleep.src.problems.cec2017 import (                        # noqa: E402
    CEC2017, functions, data_available, fetch_data,
)
from deapsleep.src.utils.storer import CEC2017_CHECKPOINTS          # noqa: E402

def one_run(host, problem, D, budget, seed, mechanisms=None):
    '''One independent run - returns error, FE spent, generations and error trajectory.'''
    np.random.seed(seed)
    random.seed(seed)
    ia = [['attr_float', random.uniform, lo, hi]
          for lo, hi in zip(problem.xl, problem.xu)]
    ip = dict(ind_type=list, weights=[-1.0], pop_type=list, pop_size=popsize(host, D))
    ev = dict(
        algorithm=host, problem=problem, n_obj=1, hof=1,
        budget=budget, ngen=10 ** 12, statparams={'min': np.min},
        mate='cxOnePoint', cxpb=0.75, mutate='mutGaussian', mu=0, sigma=0.5,
        mutpb=0.1, indpb=0.75, select='selTournament', tournsize=2,
        replacement_operator='mu_plus_lambda',
        indD_ipw=False, indD_strg='expectation',
    )
    ev.update(mechanisms or {})
    e = EVOLVERS[host](Initializer(*ia, **ip).toolbox, **ev)
    logbook, hof = e.soo()
    best = float(np.ravel(hof[0].fitness.values)[0])
    err = max(0.0, best - problem.f_star)

    nev = np.asarray(logbook.select('nevals'), float)
    run_min = np.minimum.accumulate(
        [float(np.ravel(v)[0]) for v in logbook.select('min')])
    traj = []
    for frac in CEC2017_CHECKPOINTS:
        k = int(np.searchsorted(nev, frac * budget, side='right')) - 1
        v = max(0.0, run_min[max(k, 0)] - problem.f_star)
        traj.append(0.0 if v <= 1e-8 else v)
    return (0.0 if err <= 1e-8 else err), e.nevals, len(logbook), traj

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--hosts', nargs='+', default=['lsrtde'], choices=sorted(POPSIZE))
    ap.add_argument('--dim', type=int, default=30, choices=[2, 10, 20, 30, 50, 100])
    ap.add_argument('--funcs', nargs='+', type=int, default=None,
                    help='function numbers (default: the 29 ranked ones)')
    ap.add_argument('--runs', type=int, default=25,
                    help='51 for CEC2017, 25 for CEC2024')
    ap.add_argument('--budget-factor', type=int, default=10000,
                    help='FE = factor * D; the protocol value is 10000')
    ap.add_argument('--m1', type=float, default=None, help='indD_rate')
    ap.add_argument('--m2', type=float, default=None, help='cxD_rate')
    ap.add_argument('--m3', type=float, default=None, help='popD_rate')
    ap.add_argument('--out', default=None, help='CSV output path')
    ap.add_argument('--fetch', action='store_true',
                    help='download any missing input_data first')
    args = ap.parse_args()

    D = args.dim
    funcs = args.funcs or functions()
    budget = args.budget_factor * D
    mech = {}
    if args.m1 is not None:
        mech['indD_rate'] = args.m1
    if args.m2 is not None:
        mech['cxD_rate'] = args.m2
    if args.m3 is not None:
        mech['popD_rate'] = args.m3

    if args.fetch:
        missing = [f for f in funcs if not data_available(f, D)]
        if missing:
            print(f'Fetching input data for D={D} ...')
            fetch_data(dims=(D,), funcs=missing)

    absent = [f for f in funcs if not data_available(f, D)]
    if absent:
        sys.exit(f'Missing input data for F{absent} at D={D}. Re-run with --fetch.')

    tag = ''.join(k for k, v in [('1', args.m1), ('2', args.m2), ('3', args.m3)]
                  if v is not None)
    print(f'CEC2017 suite  D={D}  FE={budget}  runs={args.runs}'
          f'  mechanisms={"M" + tag if tag else "baseline"}')
    print(f'{"host":13}{"F":>4}{"best":>12}{"worst":>12}{"median":>12}'
          f'{"mean":>12}{"std":>12}{"gens":>7}{"s/run":>8}')

    rows = []
    for host in args.hosts:
        for f in funcs:
            prob = CEC2017(func_num=f, n_var=D)
            t0 = time.time()
            res = [one_run(host, prob, D, budget, seed=s, mechanisms=mech)
                   for s in range(args.runs)]
            errs = np.array([r[0] for r in res])
            gens = int(np.median([r[2] for r in res]))
            traj = np.median(np.array([r[3] for r in res]), axis=0)
            dt = (time.time() - t0) / args.runs
            print(f'{host:13}{f:>4}{errs.min():>12.4e}{errs.max():>12.4e}'
                  f'{np.median(errs):>12.4e}{errs.mean():>12.4e}'
                  f'{errs.std():>12.4e}{gens:>7}{dt:>8.1f}')
            row = dict(host=host, func=f, dim=D, budget=budget,
                       runs=args.runs, mechanisms=tag or 'baseline',
                       best=errs.min(), worst=errs.max(),
                       median=float(np.median(errs)), mean=errs.mean(),
                       std=errs.std(), gens=gens)
            row.update({f'fe_{int(c * 100)}pct': v
                        for c, v in zip(CEC2017_CHECKPOINTS, traj)})
            rows.append(row)

    if args.out:
        import csv
        with open(args.out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f'\nwritten: {args.out}')

if __name__ == '__main__':
    main()