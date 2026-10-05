import argparse
import io
import random
import sys
import time
import warnings
from contextlib import redirect_stdout
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from deapsleep.src.core import EVOLVERS, Initializer  # noqa: E402
from deapsleep.src.core.popsize import popsize  # noqa: E402
from utils.utils import HOSTS, load_internal  # noqa: E402

def seconds_per_10k(host, problem, layer, budget, **extra):
    cfg = load_internal(layer, algorithm=host)
    ev, ini = dict(cfg['base']['evolparams']), dict(cfg['base']['initparams'])
    ev.pop('algorithm', None)
    ev.pop('target', None)
    np.random.seed(0)
    random.seed(0)
    attrs = [['attr_float', random.uniform, lo, hi]
             for lo, hi in zip(problem.xl, problem.xu)]
    ini['pop_size'] = popsize(host, problem.n_var)
    ini.update(ind_type=list, pop_type=list)
    ev.update(problem=problem, hof=1, budget=budget, save_pop=False,
              statparams={'min': np.min}, ngen=10 ** 9)
    ev.update(extra)
    e = EVOLVERS[host](Initializer(*attrs, **ini).toolbox, **ev)
    start = time.perf_counter()
    with redirect_stdout(io.StringIO()):
        e.soo()
    return (time.perf_counter() - start) / budget * 10_000 # 10,000 evaluations

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--budget', type=int, default=20_000)
    ap.add_argument('--dims', type=int, nargs='+', default=[30, 50])
    args = ap.parse_args()

    from deapsleep.src.problems.cec2017 import CEC2017, data_available
    for d in args.dims:
        if not data_available(1, d):
            print(f'no official data at D={d}; install it first', file=sys.stderr)
            return 1

    print(f'seconds per 10 000 evaluations, budget {args.budget}\n')
    header = f'{"host":<14}' + ''.join(f'{f"D={d}":>9}' for d in args.dims)
    print(header)
    worst = 0.0
    for host in HOSTS:
        row = []
        for d in args.dims:
            rate = seconds_per_10k(host, CEC2017(func_num=1, n_var=d),
                                   'single.cec2017', args.budget)
            worst = max(worst, rate)
            row.append(rate)
        print(f'{host:<14}' + ''.join(f'{r:>9.2f}' for r in row))

    print(f'\nworst: {worst:.2f} s per 10 000 evaluations')
    print(f'suggested SEC_PER_10K: {np.ceil(worst * 10) / 10:.1f}')

    from campaign.make_manifest import SEC_PER_10K, TIME_LIMITS, PHASES
    print(f'currently in make_manifest.py: {SEC_PER_10K}')
    if worst > SEC_PER_10K:
        print('  -> the estimate is optimistic; raise it')

    print('\nlongest cell of each phase against its time limit:')
    for phase, gen in PHASES.items():
        rows = list(gen())
        if not rows:
            continue
        longest = max(r['run'] * r['budget'] / 10_000 * worst for r in rows)
        limit = TIME_LIMITS.get(phase, 0)
        margin = 'no limit' if not limit else f'{limit / max(longest, 1):.1f}x margin'
        print(f'  {phase:<12} {longest / 60:6.0f} min   limit '
              f'{limit / 60:5.0f} min   {margin}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())