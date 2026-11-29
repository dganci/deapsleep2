import argparse
import io
import os
import pathlib
import random
import sys
import warnings
from contextlib import redirect_stdout
warnings.filterwarnings('ignore')
ROOT = pathlib.Path(__file__).resolve().parents[1]
for where in (ROOT, ROOT / 'campaign'):
    if str(where) not in sys.path:
        sys.path.insert(0, str(where))
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402
from deapsleep.src.core import EVOLVERS, Initializer  # noqa: E402
from deapsleep.src.core.popsize import popsize  # noqa: E402
from reference.rde import SOURCES, build, error  # noqa: E402

CEC_FLOOR = 1e-8

def floored(err: float) -> float:
    return 0.0 if float(err) <= CEC_FLOOR else float(err)

REPAIRS_PERTURBED = {'rdex': False, 'rde26': True} # for Cauchy perturbation

def package(host, func, dim, budget, seed, pop, suite, repair=None):
    '''One run of the package's host'''
    np.random.seed(seed)
    random.seed(seed)
    problem = suite(func_num=func, n_var=dim)
    attrs = [['attr_float', random.uniform, lo, hi]
             for lo, hi in zip(problem.xl, problem.xu)]
    ini = dict(ind_type=list, weights=[-1.0], pop_type=list, pop_size=pop)
    ev = dict(problem=problem, n_obj=1, hof=1, budget=budget, ngen=10 ** 9,
              statparams={'min': np.min}, algorithm=host,
              repair_perturbed=(REPAIRS_PERTURBED[host] if repair is None
                                else repair))
    evolver = EVOLVERS[host](Initializer(*attrs, **ini).toolbox, **ev)
    with redirect_stdout(io.StringIO()):
        _, hof = evolver.soo()
    return floored(float(np.ravel(hof[0].fitness.values)[0]) - 100.0 * func)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host', choices=sorted(SOURCES), default='rdex')
    ap.add_argument('--source', required=True, type=pathlib.Path,
                    help='directory holding the authors  files; see SOURCES')
    ap.add_argument('--work', type=pathlib.Path,
                    default=pathlib.Path.home() / '.cache' / 'rde-reference')
    ap.add_argument('--funcs', type=int, nargs='+',
                    default=[1, 3, 5, 7, 10, 15, 20, 25, 30])
    ap.add_argument('--dim', type=int, default=10)
    ap.add_argument('--budget', type=int, default=20_000)
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--repair-perturbed', choices=('source', 'on', 'off'),
                    default='source',
                    help='what the package does with a perturbed component that '
                         "leaves the box. 'source' is what this host's own code "
                         'does, and the only setting that measures fidelity; '
                         "'on' is what the package ships, for the box it protects")
    args = ap.parse_args()

    from deapsleep.src.problems.cec2017 import CEC2017, data_available
    if not data_available(1, args.dim):
        print(f'no official CEC2017 data at D={args.dim}; install it first',
              file=sys.stderr)
        return 1

    os.environ[f'RDE_SOURCE_{args.host.upper()}'] = str(args.source.expanduser())
    os.environ['RDE_REFERENCE_DIR'] = str(args.work.expanduser())
    build(args.host)

    pop = 435 if args.host == 'rde26' else popsize(args.host, args.dim)
    repair = {'source': None, 'on': True, 'off': False}[args.repair_perturbed]
    shows = REPAIRS_PERTURBED[args.host] if repair is None else repair
    box = 'repaired' if shows else 'left outside the box'
    print(f'{args.host}  CEC2017  D={args.dim}  {args.budget} FE  '
          f'{args.seeds} seeds  N={pop}  perturbed components {box}\n')
    print(f'{"F":>3}  {"authors  binary":>17}  {"package":>17}  '
          f'{"ratio":>8}  {"MWU p":>7}')
    split = 0
    for func in args.funcs:
        theirs = [floored(error(args.host, func, args.dim, args.budget, s))
                  for s in range(1, args.seeds + 1)]
        ours = [package(args.host, func, args.dim, args.budget, s, pop,
                        CEC2017, repair)
                for s in range(1, args.seeds + 1)]
        a, b = float(np.median(theirs)), float(np.median(ours))
        try:
            pv = float(mannwhitneyu(theirs, ours).pvalue)
        except ValueError:
            pv = 1.0
        split += pv < 0.05
        ratio = (b / a) if a else float('nan')
        print(f'{func:>3}  {a:>17.4e}  {b:>17.4e}  {ratio:>8.2f}  {pv:>7.3f}')
    print(f'\n{split} of {len(args.funcs)} functions separate at p < 0.05')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
