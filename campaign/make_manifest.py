#!/usr/bin/env python3

import argparse
import csv
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
MANIFEST = HERE / 'manifest'
sys.path.insert(0, str(HERE))  

from cells.comparisons import rows_comparisons  # noqa: E402
from cells.cost import MEASURED, SEC_PER_10K, TIME_LIMITS  # noqa: E402,F401
from cells.design import (  # noqa: E402,F401
    ABLATION, ABLATION_FUNCS, ABLATION_HOSTS, ADDITIVE, CEC2017, CEC2017C,
    CEC_BUDGET, ELITIST, ELITIST_FLAG, ESTIMATOR_FUNCS, HT_FLAGS, HT_METHODS,
    OUTSIDE_THE_BOX,
    CONSTRAINED_EXTRA, ESTIMATORS, GSUITE, HOST, MANY_OBJ, METHODS, MULTI,
    N_OBJ, NOT_ADDITIVE, NOTHING_TO_DROP, RATE_HOSTS, RATE_TAGS, RATES, RWCEC2020,
)
from cells.paper import CONFIGS, PROTOCOLS, paper_rows  # noqa: E402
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

#: The phases whose CEC2017 cells --cec-dims sets the sizes of.
BY_DIM = ('bound', 'ablation', 'rates', 'estimator', 'comparisons')

def generate(cec_dims=None) -> dict:
    '''Every phase as rows, the CEC2017 ones at cec_dims when given.'''
    return {phase: list(gen(cec_dims) if cec_dims and phase in BY_DIM else gen())
            for phase, gen in PHASES.items()}

def elitist_twins(rows) -> list:
    '''The GA's PDrop cells again, and their comparisons, under the elitist restoration.'''
    out = []
    for r in rows:
        name = r['version'].split('_')[1]
        if r['host'] != 'ga' or r['phase'] == 'ablation' or name not in ELITIST:
            continue
        twin = dict(r, version=r['version'].replace(f'ga_{name}', f'ga_{name}-e', 1))
        if r['phase'] != 'comparisons':
            twin['extra'] = f"{r['extra']} {ELITIST_FLAG}".strip()
        out.append(twin)
    return out

def ht_twins(rows) -> list:
    '''The multi-objective IDrop cells again, and their comparisons, with the paper's estimator.'''
    out = []
    for r in rows:
        name = r['version'].split('_')[1]
        if (r['folder'] not in MULTI or r['folder'] in OUTSIDE_THE_BOX
                or r['phase'] not in ('multi', 'comparisons')
                or name.removesuffix('-e') not in HT_METHODS):
            continue
        twin = dict(r, version=r['version'].replace(f'ga_{name}', f'ga_{name}-ht', 1))
        if r['phase'] != 'comparisons':
            twin['extra'] = f"{r['extra']} {HT_FLAGS}".strip()
        out.append(twin)
    return out

def read_generations(path) -> dict:
    '''generations.csv: how many generations each baseline ran, by host, folder and size.'''
    if not pathlib.Path(path).exists():
        raise SystemExit(f'no {path}: it is written by  python campaign/generations.py, '
                         'from the logbooks of the baselines that have run')
    with open(path, newline='', encoding='utf-8') as handle:
        return {(r['host'], r['folder'], r['dim']): int(r['ngen'])
                for r in csv.DictReader(handle)}

def size_of(row) -> str:
    '''The size a version's name carries, the way generations.py reads it.'''
    m = re.search(r'_D(\d+)$', row['version'])
    return m.group(1) if m else ''

def done(directory) -> set:
    '''The cells a manifest directory already holds; a comparison by both of its sides.'''
    held = set()
    for tsv in pathlib.Path(directory).glob('*.tsv'):
        for line in tsv.read_text(encoding='utf-8').splitlines():
            f = line.split('\t')
            if len(f) == len(FIELDS):
                held.add((f[2], f[3], f[5] if f[0] == 'comparisons' else ''))
    return held

def flag_of(row, flag: str):
    '''The value a row's extra arguments give to --flag.'''
    for piece in str(row.get('extra') or '').split():
        if piece.startswith(f'--{flag}='):
            return piece.split('=', 1)[1]
    return None

def skipped(row) -> bool:
    '''A cell of IDrop's on a problem it can drop no variable from.'''
    layers = str(row.get('mech') or '').split(',')
    return row['folder'] in NOTHING_TO_DROP and any(m in ('idrop', 'm1') for m in layers)

def build(hosts=None, dims=None, funcs=None, mechs=None, phases=None,
          cxmode=None, with_skipped=False, cec_dims=None, elitist=False,
          ht=False, generations=None, exclude=None, paper=None) -> dict:
    '''Every phase as rows, seeded over the whole campaign and only then filtered.'''
    if paper:
        # the paper's own seeds, 42 to 71 on every problem, so its cells are its runs
        rows = paper_rows(*paper)
    else:
        rows = generate(cec_dims)
        if elitist:
            rows = {p: phase_rows + elitist_twins(phase_rows)
                    for p, phase_rows in rows.items()}
        if ht:
            rows = {p: phase_rows + ht_twins(phase_rows) for p, phase_rows in rows.items()}
        first = {instance_key(r['folder'], r.get('extra', ''))
                 for phase_rows in generate().values() for r in phase_rows}
        register_seeds((r for phase_rows in rows.values() for r in phase_rows), first=first)
        for phase_rows in rows.values():
            for r in phase_rows:
                r['seed'] = seed_for(r['folder'], r.get('extra', ''))
        # a size the bound phase now runs is one the reference phase no longer has to
        held = {(r['folder'], r['version'])
                for p, phase_rows in rows.items() if p != 'reference' for r in phase_rows}
        rows['reference'] = [r for r in rows['reference']
                             if (r['folder'], r['version']) not in held]

    if not with_skipped:
        rows = {p: [r for r in phase_rows if not skipped(r)]
                for p, phase_rows in rows.items()}

    if phases is not None:
        rows = {p: r for p, r in rows.items() if p in set(phases)}

    want_host = None if hosts is None else set(hosts)
    want_dim = None if dims is None else {str(d) for d in dims}
    want_func = None if funcs is None else {str(f) for f in funcs}
    want_mech = None if mechs is None else set(mechs)

    if cxmode:
        # the idrop layer declares 'shared'; this writes the other reading onto
        # every cell that uses it, so the whole campaign can run either way
        for phase_rows in rows.values():
            for r in phase_rows:
                if 'idrop' in str(r.get('mech') or '').split(','):
                    r['extra'] = (f"{r['extra']} "
                                  f'--indD_cx_mode={cxmode[0]}').strip()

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
        if generations is not None and (r['host'], r['folder'], size_of(r)) not in generations:
            return False
        return True

    out = {p: [r for r in phase_rows if keep(r)]
           for p, phase_rows in rows.items() if p != 'comparisons'}
    if generations is not None:
        for phase_rows in out.values():
            for r in phase_rows:
                n = generations[(r['host'], r['folder'], size_of(r))]
                r['budget'] = 0
                r['extra'] = f"{r['extra']} --ngen={n}".strip()
    if 'comparisons' in rows:
        # a pairing survives only when both of its sides did, in its own folder:
        # ga_idrop is a cell in sixty of them
        alive = {(r['folder'], r['version'])
                 for phase_rows in out.values() for r in phase_rows}
        out['comparisons'] = [r for r in rows['comparisons']
                              if (r['folder'], r['version']) in alive
                              and (r['folder'], r['mech']) in alive]
    if exclude is not None:
        out = {p: [r for r in phase_rows
                   if (r['folder'], r['version'],
                       r['mech'] if p == 'comparisons' else '') not in exclude]
               for p, phase_rows in out.items()}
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

def write_skipped(rows: list, out_dir: pathlib.Path) -> pathlib.Path:
    '''The cells left out because IDrop drops nothing there, with the size that says why.'''
    path = pathlib.Path(out_dir) / 'skipped.txt'
    if not rows:
        path.unlink(missing_ok=True)
        return path
    head = ('# not written: IDrop always keeps two variables, so on a problem of two\n'
            '# it drops nothing and the cell would be its own baseline\n')
    cols = ('phase', 'folder', 'version', 'mech')
    path.write_text(head + '\t'.join(cols + ('n_var',)) + '\n' + ''.join(
        '\t'.join([*(str(r[c]) for c in cols), str(NOTHING_TO_DROP[r['folder']])]) + '\n'
        for r in rows))
    return path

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
    ap.add_argument('--cx-mode', choices=('shared', 'independent'), default=None,
                    dest='cxmode',
                    help="how M2 gets its subspace when it rides on M1. The "
                         "idrop layer says 'shared', one mask for the scoring "
                         "and the variation; 'independent' draws a second one at "
                         'the same rate, and writes a subset to run that way')
    ap.add_argument('--cec-dims', type=int, nargs='+', metavar='D', dest='cec_dims',
                    choices=sorted(CEC_BUDGET),
                    help='the sizes the CEC2017 phases run at, each with its '
                         'protocol budget of 10000 x D. Default: 10 30')
    ap.add_argument('--elitist', action='store_true',
                    help="add the GA's PDrop methods under the elitist "
                         f"restoration ({ELITIST_FLAG}), as <method>-e")
    ap.add_argument('--ht', action='store_true',
                    help="add every multi-objective IDrop method again with the "
                         f"paper's estimator ({HT_FLAGS}), as <method>-ht")
    ap.add_argument('--generations', default=None, metavar='CSV',
                    help='run every cell for the generations its baseline ran, '
                         'from the table campaign/generations.py writes, '
                         'instead of to the evaluation budget. A cell whose '
                         'baseline is not in the table is not written')
    ap.add_argument('--paper', nargs=2, metavar=('CONFIG', 'PROTOCOL'), default=None,
                    help='write the re-evaluation of Ganci & Correia (2026) instead of '
                         f'the campaign: CONFIG one of {", ".join(CONFIGS)}, PROTOCOL '
                         f'one of {", ".join(PROTOCOLS)}')
    ap.add_argument('--exclude', default=None, metavar='DIR',
                    help='leave out the cells a manifest directory already holds')
    ap.add_argument('--phases', nargs='+', metavar='P', choices=sorted(PHASES),
                    help='write only these phases. Choices: '
                         + ', '.join(sorted(PHASES)))
    ap.add_argument('--out', default=None, metavar='DIR',
                    help='where to write. Defaults to campaign/manifest, or to '
                         'campaign/manifest/only-<selection> when a filter is given')
    args = ap.parse_args()
    if args.paper and (args.paper[0] not in CONFIGS or args.paper[1] not in PROTOCOLS):
        ap.error(f'--paper takes one of {sorted(CONFIGS)} and one of {sorted(PROTOCOLS)}')

    picked = dict(hosts=args.hosts, dims=args.dims, funcs=args.funcs,
                  mechs=args.mechanisms, phases=args.phases,
                  cxmode=[args.cxmode] if args.cxmode else None,
                  cec_dims=args.cec_dims, elitist=args.elitist, ht=args.ht,
                  generations=args.generations and read_generations(args.generations),
                  exclude=args.exclude and done(args.exclude), paper=args.paper)
    subset = any(v for v in picked.values())

    if subset:
        tag = '_'.join(f'{k}-' + '-'.join(sorted(str(x) for x in v))
                       for k, v in picked.items()
                       if v and isinstance(v, (list, tuple)))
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
    left_out = [r for p, phase_rows in build(**picked, with_skipped=True).items()
                if p != 'comparisons' for r in phase_rows if skipped(r)]
    report = write_skipped(left_out, out_dir)

    for phase, phase_rows in rows.items():
        hours = sum(r['run'] * r['budget'] / 10_000 * SEC_PER_10K
                    for r in phase_rows) / 3600
        of = f' of {len(full.get(phase, phase_rows))}' if subset else ''
        where = out_dir / f'{phase}.tsv'
        print(f'{phase:12s} {len(phase_rows):6d}{of} cells  ~{hours:8.0f} hours CPU'
              f'  -> {where if phase_rows else "(nothing to run)"}')
        if args.estimate and phase != 'comparisons' and phase_rows:
            per_cell = [r['run'] * r['budget'] / 10_000 * SEC_PER_10K / 60
                        for r in phase_rows]
            print(f'{"":12s} {"":6s}        longest cell ~{max(per_cell):.0f} min, '
                  f'median ~{sorted(per_cell)[len(per_cell) // 2]:.0f} min')

    if left_out:
        print(f'\nnot written: {len(left_out)} IDrop cells on '
              f'{len({r["folder"] for r in left_out})} two-variable problems, where '
              f'it drops nothing - and their comparisons with them -> {report}')

    if subset:
        empty = sorted(p for p, r in rows.items() if not r)
        if empty:
            asked = '  '.join(f'--{k} ' + ' '.join(str(x) for x in v)
                              for k, v in picked.items()
                              if v and isinstance(v, (list, tuple)))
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