#!/usr/bin/env python3

import argparse
import pathlib
import sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts._hostrun import error_of  # noqa: E402
from utils.utils import protocol_budget  # noqa: E402

MINION = {'lshade': 'LSHADE', 'nlshade-rsp': 'NLSHADE_RSP', 'lsrtde': 'LSRTDE'}

def ours(host, func_num, dim, budget, seed):
    '''One run of this package's host, returning the error f(x) - f*.'''
    return error_of((host, func_num, dim, budget, seed))

def theirs(host, func_num, dim, budget, seed):
    '''The same run through minionpy, which carries the authors' C++.'''
    import minionpy as mp
    from deapsleep.src.problems.cec2017.problem import cec2017

    problem = cec2017(dim, func_num=func_num)

    def f(X, _=None):
        return np.ravel(problem.evaluate(np.atleast_2d(np.asarray(X, float)),
                                         return_values_of=['F'])).tolist()

    bounds = list(zip(np.asarray(problem.xl, float).tolist(),
                      np.asarray(problem.xu, float).tolist()))
    value = float(getattr(mp, MINION[host])(func=f, bounds=bounds, maxevals=budget,
                                            seed=seed).optimize().fun)
    return max(0.0, value - float(problem.f_star))

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host', required=True, choices=sorted(MINION))
    ap.add_argument('--dim', type=int, default=10)
    ap.add_argument('--funcs', type=int, nargs='+', default=[1, 5, 7, 10, 21])
    ap.add_argument('--runs', type=int, default=7)
    ap.add_argument('--budget', type=int, default=None,
                    help='default: the protocol, 10000 x D')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    try:
        import minionpy  # noqa: F401
    except ImportError:
        raise SystemExit(
            'minionpy is not installed\' code:\n'
            "  pip install -e '.[reference]'") from None

    from scipy.stats import mannwhitneyu
    budget = args.budget or protocol_budget(args.dim)
    print(f'{args.host}: {args.runs} runs at D={args.dim}, {budget} evaluations each\n'
          f'{"":6}{"this package":>14}{"the authors":>14}{"p":>8}')
    worst = 1.0
    for func_num in args.funcs:
        a = [ours(args.host, func_num, args.dim, budget, args.seed + r)
             for r in range(args.runs)]
        b = [theirs(args.host, func_num, args.dim, budget, args.seed + 1000 + r)
             for r in range(args.runs)]
        p = float(mannwhitneyu(a, b).pvalue) if len(set(a + b)) > 1 else 1.0
        worst = min(worst, p)
        print(f'F{func_num:<5}{np.median(a):>14.5g}{np.median(b):>14.5g}{p:>8.3f}')
    print(f'\nsmallest p: {worst:.3f}. This is a check, not a proof: with {args.runs} '
          f'runs\nonly a gross difference shows, and the campaign\'s reference phase is '
          f'the real one.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
