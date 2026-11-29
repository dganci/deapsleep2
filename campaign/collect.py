#!/usr/bin/env python3
# Collect the campaign into the tables a paper carries

import argparse
import pathlib
import sys
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
FIELDS = 10
sys.path.insert(0, str(HERE))   # resolves as a package

from analysis.auditing import audit, skipped  # noqa: E402
from analysis.designs import cells, design_of, designs  # noqa: E402,F401
from analysis.reading import (  # noqa: E402,F401
    LABEL, METHODS, VERSION_RE, read_mo_tables, read_tables,
)
from analysis.statistics import (  # noqa: E402,F401
    ALPHA, a12, friedman, holm, verdict, winners,
)

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='~/deapsleep2-results')
    ap.add_argument('--out', default=str(HERE / 'tables'))
    ap.add_argument('--manifest', default=None, metavar='DIR',
                    help='the campaign this run was meant to be - what a cell '
                         'has to be missing from to be reported. Point it at a '
                         'subset written by make_manifest.py --hosts, or every '
                         'cell of the other algorithms reads as absent')
    args = ap.parse_args()

    root = pathlib.Path(args.results).expanduser()
    out = pathlib.Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    tab = read_tables(root)
    mo = read_mo_tables(root)
    if tab.empty and mo.empty:
        raise SystemExit(
            f'no cec_table.csv and no mo_table.csv under {root}: '
            'has the comparison phase run?')
    if not tab.empty:
        tab.to_csv(out / 'cec_table.csv', index=False)
        friedman(tab).to_csv(out / 'friedman.csv')
        winners(tab).to_csv(out / 'winners.csv', index=False)
    if not mo.empty:
        mo.to_csv(out / 'mo_table.csv', index=False)
        friedman(mo, value='IGD').to_csv(out / 'mo_friedman.csv')
        mo.pivot_table(index='problem', columns='method', values='Feasible (%)',
                       aggfunc='first').to_csv(out / 'mo_feasibility.csv')
        pd.concat([winners(mo, value='IGD'),
                   winners(mo, value='Hypervolume', lower_is_better=False)],
                  ignore_index=True).to_csv(out / 'mo_winners.csv', index=False)

    manifest_dir = args.manifest and pathlib.Path(args.manifest).expanduser()
    absent, unusable, uncompared, expected = audit(root, tab, manifest_dir, mo=mo)
    left_out = skipped(manifest_dir)
    lines = [f'# {len(absent)} never produced anything']
    lines += [f'{a}/{b}' for a, b in absent]
    lines += ['', f'# {len(unusable)} left a folder but nothing readable in it '
                  '(killed part-way? rerun these)']
    lines += [f'{a}/{b}' for a, b in unusable]
    lines += ['', f'# {len(uncompared)} ran but were never compared, so they are '
                  'in no table (rerun PHASE=comparisons for these)']
    lines += [f'{a}/{b}' for a, b in uncompared]
    lines += ['', f'# {len(left_out)} not run, by design: IDrop drops nothing on a '
                  'problem of two variables (skipped.txt, beside the manifests)']
    lines += [f'{folder}/{version}  ({n_var} variables)'
              for _, folder, version, _, n_var in left_out]
    (out / 'missing.txt').write_text('\n'.join(lines) + '\n')

    print(f'{len(tab)} single-objective rows from '
          f'{tab["problem"].nunique() if not tab.empty else 0} problems, '
          f'{len(mo)} multi-objective rows from '
          f'{mo["problem"].nunique() if not mo.empty else 0} -> {out}')
    print(f'cells absent:     {len(absent)} of {len(expected)}')
    print(f'cells unusable:   {len(unusable)}'
          + ('   <- look at missing.txt' if unusable else ''))
    print(f'never compared:   {len(uncompared)}'
          + ('   <- look at missing.txt' if uncompared else ''))
    print(f'skipped by design: {len(left_out)}')
    verdicts = winners(tab)
    if not verdicts.empty:
        print('\n', verdicts.groupby(['method', 'verdict']).size().unstack(fill_value=0))
    mo_verdicts = winners(mo, value='IGD')
    if not mo_verdicts.empty:
        print('\nmulti-objective, on IGD\n',
              mo_verdicts.groupby(['method', 'verdict']).size().unstack(fill_value=0))

if __name__ == '__main__':
    main()
