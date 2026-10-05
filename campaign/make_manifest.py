#!/usr/bin/env python3

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
MANIFEST = HERE / 'manifest'
sys.path.insert(0, str(HERE))  

from cells.comparisons import rows_comparisons  # noqa: E402
from cells.cost import MEASURED, SEC_PER_10K, TIME_LIMITS  # noqa: E402,F401
from cells.design import (  # noqa: E402,F401
    ABLATION, ABLATION_FUNCS, ABLATION_HOSTS, ADDITIVE, CEC2017, CEC2017C,
    CONSTRAINED_EXTRA, ESTIMATORS, GSUITE, HOST, MANY_OBJ, METHODS, MULTI,
    N_OBJ, NOT_ADDITIVE, RATE_HOSTS, RATE_TAGS, RATES, RWCEC2020,
)
from cells.phases import (  # noqa: E402,F401
    BOUND_DIMS, rows_ablation, rows_bound, rows_constrained, rows_estimator,
    rows_multi, rows_rates, rows_reference,
)
from cells.seeds import (  # noqa: E402,F401
    SEED_BASE, SEED_STRIDE, _seeds, instance_key, register_seeds, seed_for,
)

PHASES = {
    'bound': rows_bound,
    'constrained': rows_constrained,
    'multi': rows_multi,
    'ablation': rows_ablation,
    'rates': rows_rates,
    'estimator': rows_estimator,
    'reference': rows_reference,
    'comparisons': rows_comparisons,
}

FIELDS = ['phase', 'problem', 'folder', 'version', 'host', 'mech',
          'run', 'budget', 'seed', 'extra']

def flag_of(row, flag: str):
    '''The value a row's extra arguments give to --flag.'''
    for piece in str(row.get('extra') or '').split():
        if piece.startswith(f'--{flag}='):
            return piece.split('=', 1)[1]
    return None

def build(hosts=None, dims=None, funcs=None, mechs=None, phases=None) -> dict:
    '''Every phase as rows, seeded over the whole campaign and only then filtered.'''
    rows = {phase: list(gen()) for phase, gen in PHASES.items()}
    register_seeds(r for phase_rows in rows.values() for r in phase_rows)
    for phase_rows in rows.values():
        for r in phase_rows:
            r['seed'] = seed_for(r['folder'], r.get('extra', ''))

    if phases is not None:
        rows = {p: r for p, r in rows.items() if p in set(phases)}

    want_host = None if hosts is None else set(hosts)
    want_dim = None if dims is None else {str(d) for d in dims}
    want_func = None if funcs is None else {str(f) for f in funcs}
    want_mech = None if mechs is None else set(mechs)

    def keep(r) -> bool:
        if want_host is not None and r['host'] not in want_host:
            return False
        if want_dim is not None and flag_of(r, 'n_var') not in want_dim:
            return False
        if want_func is not None and flag_of(r, 'func_num') not in want_func:
            return False
        if want_mech is not None:
            layers = {m for m in str(r.get('mech') or '').split(',') if m}
            if not layers <= want_mech:      # the baseline, with none, always passes
                return False
        return True

    out = {p: [r for r in phase_rows if keep(r)]
           for p, phase_rows in rows.items() if p != 'comparisons'}
    if 'comparisons' in rows:
        # a pairing survives only when both of its sides did
        alive = {r['version'] for phase_rows in out.values() for r in phase_rows}
        out['comparisons'] = [r for r in rows['comparisons']
                              if r['version'] in alive and r['mech'] in alive]
    return out

def write(rows: dict, out_dir: pathlib.Path) -> int:
    '''One file per phase, and no file at all for a phase with nothing in it.'''
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for phase, phase_rows in rows.items():
        path = out_dir / f'{phase}.tsv'
        if not phase_rows:
            path.unlink(missing_ok=True)
            continue
        path.write_text(''.join(
            '\t'.join(str(r[c]) or '-' for c in FIELDS) + '\n' for r in phase_rows))
    return sum(len(r) for r in rows.values())

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--estimate', action='store_true', help='print the cost estimate')
    ap.add_argument('--hosts', nargs='+', metavar='HOST', choices=HOST,
                    help='write only the cells of these algorithms, in every '
                         'phase. Choices: ' + ', '.join(HOST))
    ap.add_argument('--dims', type=int, nargs='+', metavar='D',
                    help='keep only cells whose --n_var is one of these. The '
                         'multi and constrained problems carry their dimension '
                         'in their configuration file instead, so naming --dims '
                         'leaves those two phases empty')
    ap.add_argument('--funcs', type=int, nargs='+', metavar='F',
                    help='keep only cells on these function numbers')
    ap.add_argument('--mechanisms', nargs='+', metavar='M',
                    help='keep only cells running these dropout layers. The '
                         'baselines come with them: a method cell cannot be '
                         'compared without the one it is paired against')
    ap.add_argument('--phases', nargs='+', metavar='P', choices=sorted(PHASES),
                    help='write only these phases. Choices: '
                         + ', '.join(sorted(PHASES)))
    ap.add_argument('--out', default=None, metavar='DIR',
                    help='where to write. Defaults to campaign/manifest, or to '
                         'campaign/manifest/only-<selection> when a filter is given')
    args = ap.parse_args()

    picked = dict(hosts=args.hosts, dims=args.dims, funcs=args.funcs,
                  mechs=args.mechanisms, phases=args.phases)
    subset = any(v for v in picked.values())

    if subset:
        tag = '_'.join(f'{k}-' + '-'.join(sorted(str(x) for x in v))
                       for k, v in picked.items() if v)
        out_dir = pathlib.Path(args.out) if args.out else (
            MANIFEST / f'only-{tag}')
        if out_dir.resolve() == MANIFEST.resolve():
            ap.error('a filter writes a subset; sending it to campaign/manifest '
                     'would replace the campaign with it. Leave --out off, or '
                     'name a different directory.')
    else:
        out_dir = pathlib.Path(args.out) if args.out else MANIFEST

    full = build()
    rows = build(**picked)
    total = write(rows, out_dir)

    for phase, phase_rows in rows.items():
        hours = sum(r['run'] * r['budget'] / 10_000 * SEC_PER_10K
                    for r in phase_rows) / 3600
        of = f' of {len(full[phase])}' if subset else ''
        where = out_dir / f'{phase}.tsv'
        print(f'{phase:12s} {len(phase_rows):6d}{of} cells  ~{hours:8.0f} hours CPU'
              f'  -> {where if phase_rows else "(nothing to run)"}')
        if args.estimate and phase != 'comparisons' and phase_rows:
            per_cell = [r['run'] * r['budget'] / 10_000 * SEC_PER_10K / 60
                        for r in phase_rows]
            print(f'{"":12s} {"":6s}        longest cell ~{max(per_cell):.0f} min, '
                  f'median ~{sorted(per_cell)[len(per_cell) // 2]:.0f} min')

    if subset:
        empty = sorted(p for p, r in rows.items() if not r)
        if empty:
            asked = '  '.join(f'--{k} ' + ' '.join(str(x) for x in v)
                              for k, v in picked.items() if v)
            print(f'no cells in: {", ".join(empty)} - nothing in them matches '
                  f'{asked}. Each phase runs its own fixed set of hosts and '
                  f'functions, and the multi and constrained problems take '
                  f'their dimension from their configuration rather than from '
                  f'--n_var, so naming --dims leaves those two empty.')
        print(f'\nsubset: {total} cells of {sum(len(r) for r in full.values())}, '
              f'in {out_dir}')
        print(f'submit with:  PHASE=<phase> MANIFEST_DIR={out_dir} '
              f'sbatch --array=1-N campaign/run.sbatch')
    else:
        print(f'\ntotal: {total} cells')

if __name__ == '__main__':
    main()