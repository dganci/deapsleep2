import argparse
import pathlib
import sys
import time
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / 'scripts', ROOT / 'campaign'):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from baselines.references import budget_for, seed_for  # noqa: E402
from baselines.cli import (  # noqa: E402
    common_arguments, draw, write,
)
from baselines.agreement import (  # noqa: E402
    agreement, runs_needed, summarise,
)
from baselines.statistics import acceptance  # noqa: E402
from campaign.reference.multi import (  # noqa: E402
    INDICATORS, RUNNERS, indicators_of, operators_of, problem_of,
)
from campaign.validate_baselines import verdict_of  # noqa: E402
from scripts._multirun import fronts_of  # noqa: E402
from utils.paths import (  # noqa: E402
    CONFIG_DIR,
)

FALLBACK_SEED = 20260101
FALLBACK_BUDGET = 100000

def every_layer():
    '''Every multi-objective layer in the package.'''
    folder = pathlib.Path(CONFIG_DIR) / 'problems' / 'multi'
    return sorted(q.stem for q in folder.glob('*.yaml'))

def host_for(layer: str) -> str:
    '''A host scheme for a specific layer.'''
    from utils.utils import load_internal

    operator = str(load_internal(f'multi.{layer}')['base']['evolparams']
                   .get('replacement_operator', ''))
    return 'nsga3' if operator.endswith('nsga3') else 'nsga2'

def seeds_for(layer: str, runs: int, override) -> list:
    '''The campaign's own seeds for this layer.'''
    base = override if override is not None else seed_for(layer, 'ga_base')
    return [int(base if base is not None else FALLBACK_SEED) + i
            for i in range(int(runs))]

def reference_fronts(layer: str, host: str, budget: int, seeds) -> list:
    '''The front of every reference run of one layer.'''
    run = RUNNERS[host][0]
    problem, pop = problem_of(layer)
    operators = operators_of(layer)
    return [run(problem, budget, int(s), pop, operators) for s in seeds]

def budget_of(layer: str, override) -> int:
    '''The evaluations this layer is run with.'''
    if override is not None:
        return int(override)
    found = budget_for(layer, 'ga_base')
    return int(found) if found is not None else FALLBACK_BUDGET

def measure(layers, host, runs, budget, seed, jobs):
    '''Both sides of every layer, as an indicator sample each.'''
    out = []
    started = time.time()
    for number, layer in enumerate(layers, start=1):
        against = host or host_for(layer)
        seeds = seeds_for(layer, runs, seed)
        # a name of its own: assigning back into `budget` made every layer
        # after the first inherit the first one's, which is invisible while
        # they all share a budget and wrong the moment one does not
        evaluations = budget_of(layer, budget)
        problem, _ = problem_of(layer)
        ours = [indicators_of(f, problem)
                for f in fronts_of(layer, evaluations, seeds, jobs)]
        theirs = [indicators_of(f, problem)
                  for f in reference_fronts(layer, against, evaluations,
                                            seeds)]
        out.append(dict(layer=layer, number=number, against=against,
                        seeds=seeds,
                        ours={k: [r[k] for r in ours] for k in INDICATORS},
                        theirs={k: [r[k] for r in theirs] for k in INDICATORS}))
        print(f'  {layer:12s} vs {against:5s} '
              + '   '.join(f'{k} {np.median(out[-1]["ours"][k]):10.5g} against '
                           f'{np.median(out[-1]["theirs"][k]):10.5g}'
                           for k in INDICATORS)
              + f'   ({time.time() - started:.0f}s)', flush=True)
    return out

def rows_of(measured, indicator: str) -> pd.DataFrame:
    '''One row per layer, in the columns the panel and the statistics read.'''
    rows = []
    for cell in measured:
        ours = np.asarray(cell['ours'][indicator], float)
        theirs = np.asarray(cell['theirs'][indicator], float)
        band = {'best': float(theirs.min()), 'worst': float(theirs.max()),
                'median': float(np.median(theirs))}
        rows.append(dict(
            host=f"{cell['against']}_multi", suite='multi', dim=0,
            func=cell['number'], label=cell['layer'], indicator=indicator,
            verdict=verdict_of(float(np.median(ours)), band),
            reached=float(np.median(ours)),
            reached_best=float(ours.min()), reached_worst=float(ours.max()),
            runs=int(ours.size), ref_best=band['best'], ref_worst=band['worst'],
            ref_median=band['median'], ref_runs=int(theirs.size),
            ref_kind='reference',
            **{k: v for k, v in agreement(ours, theirs).items()
               if k not in ('runs', 'ref_runs', 'median', 'ref_median')}))
    return pd.DataFrame(rows)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default=None, choices=sorted(RUNNERS),
                    help='override the reference implementation; by default '
                         'each layer is checked against the one it configures')
    ap.add_argument('--layers', nargs='+', default=None, metavar='LAYER',
                    help='default: every multi-objective layer in the package')
    common_arguments(
        ap, runs=51,
        runs_help='per side; below what agreement.runs_needed() reports, '
                  'no equivalence can be claimed')
    args = ap.parse_args()

    layers = args.layers or every_layer()
    need = runs_needed()
    print(f'{"=" * 72}')
    print(f'the multi-objective baseline against pymoo, a third party\'s '
          f'implementation:\n{len(layers)} layers, {args.runs} runs a side of '
          f'their own budget, on {" and ".join(INDICATORS)}.')
    if args.runs < need:
        print(f'\nWARNING: {args.runs} runs a side cannot support an '
              f'equivalence claim; {need} can. Differences will still be '
              f'detected, but "in line with" will read False throughout.')
    print()
    measured = measure(layers, args.host, args.runs, args.budget,
                       args.seed, args.jobs)

    tables = {k: rows_of(measured, k) for k in INDICATORS}
    for indicator, table in tables.items():
        print(f'\n--- {indicator}\n')
        print(summarise(table.to_dict('records')))
        print()
        print(acceptance(table, args.runs, args.runs))

    write(pd.concat(tables.values(), ignore_index=True), args.out,
          'multi_baseline_check.csv')

    if args.figure:
        for indicator, table in tables.items():
            draw([table], args.format, xlabel='problem', ylabel=indicator,
                 stem=f'multi_baseline_vs_reference_{indicator.lower()}')
    return 0

if __name__ == '__main__':
    sys.exit(main())
