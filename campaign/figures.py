#!/usr/bin/env python3
# The campaign's figures: the command line over the panels in campaign/plots/.

import argparse
import pathlib
import sys
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from deapsleep.src.utils.acmstyle import use_acm_style  # noqa: E402
from plots import (  # noqa: E402
    ablation, baseline_vs_reference, critical_difference, effect_size,
    feasibility, fronts, rate_sensitivity, save_figure, substitution_heatmap,
    substitution_runs, trajectories, win_tie_loss,
)

_save = save_figure

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', default=str(HERE / 'tables'),
                    help='where collect.py wrote its CSVs')
    ap.add_argument('--out', default=str(HERE / 'figures'))
    ap.add_argument('--format', default='pdf', choices=['pdf', 'svg', 'png'],
                    help='vector by default: a raster figure in a submission '
                         'is a figure that comes back')
    args = ap.parse_args()

    state = use_acm_style()
    if state != 'latex':
        print('WARNING: not the ACM typeface; see the message above.')

    tables = pathlib.Path(args.tables).expanduser()
    out = pathlib.Path(args.out).expanduser()

    def load(name):
        path = tables / name
        if not path.exists():
            print(f'  (no {name}; run campaign/collect.py first)')
            return pd.DataFrame()
        return pd.read_csv(path, index_col=0 if name.endswith(('friedman.csv',
                                                                'feasibility.csv'))
                           else None)

    made = []
    made += critical_difference(load('friedman.csv'), out, args.format)
    win = load('winners.csv')
    made += win_tie_loss(win, out, args.format)
    made += effect_size(win, out, args.format)

    made += critical_difference(load('mo_friedman.csv'), out, args.format,
                                prefix='mo_critical_difference')
    mo_win = load('mo_winners.csv')
    if not mo_win.empty and 'metric' in mo_win:
        for metric, g in mo_win.groupby('metric'):
            slug = str(metric).lower()
            made += win_tie_loss(g, out, args.format, name=f'mo_win_tie_loss_{slug}')
            made += effect_size(g, out, args.format, name=f'mo_effect_size_{slug}')
    made += feasibility(load('mo_feasibility.csv'), out, args.format)
    made += fronts(load('fronts.csv'), out, args.format)

    tab = load('cec_table.csv')
    made += rate_sensitivity(tab, out, args.format)
    made += ablation(tab, out, args.format)
    made += trajectories(load('traces.csv'), out, args.format)
    checks = sorted(tables.glob('reference_check*.csv'))
    if not checks:
        print('  (no reference_check*.csv; run campaign/validate_baselines.py first)')
    for path in checks:
        made += baseline_vs_reference(pd.read_csv(path), out, args.format)

    subs = load('substitution.csv')
    if subs.empty:
        print('  (no substitution.csv; run campaign/substitution.py first)')
    made += substitution_heatmap(subs, out, args.format)
    made += substitution_runs(subs, out, args.format)

    for path in sorted(tables.glob('multi_baseline_check*.csv')):
        made += baseline_vs_reference(pd.read_csv(path), out, args.format,
                                      xlabel='problem', ylabel='IGD',
                                      stem='multi_baseline_vs_reference')

    if not made:
        print('nothing to draw: no table had usable rows.')
        return 1
    for path in made:
        print(f'  {path}')
    print(f'\n{len(made)} figures -> {out}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())