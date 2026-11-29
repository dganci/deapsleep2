#!/usr/bin/env python3

import argparse
import concurrent.futures
import os
import pathlib
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from run_local import SINGLE_THREADED, command, read_manifest  # noqa: E402

RUN_PHASES = ('bound', 'constrained', 'multi', 'ablation', 'rates', 'estimator',
              'reference')

PER_HOST = {'rates': 4} # n. of comparisons w/ different rates, to keep for sensitivity analysis
WANTED_FIGURES = ('rate_sensitivity', 'ablation',
                  'substitution_D10', 'substitution_D30')

def cells_by_phase() -> dict:
    '''Every run cell of every phase (folder, version).'''
    return {phase: {(row[2], row[3]): row for row in read_manifest(phase)}
            for phase in RUN_PHASES}

def plan(per_phase: int) -> tuple[list, list]:
    '''The cells to run and the comparisons to make: a few of each phase, spread over hosts.'''
    by_phase = cells_by_phase()
    everything = {key: row for cells in by_phase.values() for key, row in cells.items()}
    chosen, pairs, seen = {}, [], {phase: set() for phase in RUN_PHASES}
    taken: dict = {}

    for row in read_manifest('comparisons'):
        key, base = (row[2], row[3]), (row[2], row[5])
        phase = next((p for p in RUN_PHASES if key in by_phase[p]), None)
        if phase is None or base not in everything:
            continue
        host = row[4]
        if host not in seen[phase] and len(seen[phase]) >= per_phase:
            continue
        if taken.get((phase, host), 0) >= PER_HOST.get(phase, 1):
            continue
        seen[phase].add(host)
        taken[(phase, host)] = taken.get((phase, host), 0) + 1
        chosen[key] = everything[key]
        chosen[base] = everything[base]
        pairs.append(row)

    for phase in RUN_PHASES:
        if seen[phase]:
            continue
        for key, row in list(by_phase[phase].items())[:per_phase]:
            chosen[key] = row
    return list(chosen.values()), pairs

def shrink(row: list, runs: int, budget: int) -> list:
    row = list(row)
    if row[0] != 'comparisons':
        row[6], row[7] = str(runs), str(budget)
    return row

def run_one(row, env, timeout):
    started = time.time()
    for cmd in command(row):
        try:
            done = subprocess.run(cmd, cwd=ROOT, env=env, check=False,
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return row, False, time.time() - started, f'timed out after {timeout}s'
        if done.returncode != 0:
            tail = (done.stderr or done.stdout or '').strip().splitlines()[-4:]
            return row, False, time.time() - started, '\n        '.join(tail)
    return row, True, time.time() - started, ''

def sweep(rows, env, jobs, timeout, label):
    '''Run a list of cells, printing one line each, and return what failed.'''
    print(f'\n--- {label}: {len(rows)} cells')
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_one, row, env, timeout) for row in rows]
        for done in concurrent.futures.as_completed(futures):
            row, ok, took, why = done.result()
            print(f'  {"ok  " if ok else "FAIL"} {row[0]:<12} {row[3]:<28} '
                  f'({took:.0f}s)', flush=True)
            if not ok:
                failed.append((row, why))
                print(f'        {why}', flush=True)
    return failed

def report(tables: pathlib.Path, pairs, results: pathlib.Path,
           figures: pathlib.Path | None = None) -> list:
    '''What the tables have to carry for the campaign to be worth submitting.'''
    import pandas as pd

    complaints = []
    for name in WANTED_FIGURES if figures is not None else ():
        if not list(figures.glob(f'{name}.*')):
            complaints.append(f'{name} was not drawn')
    for name in ('cec_table.csv', 'friedman.csv', 'winners.csv'):
        if not (tables / name).exists():
            complaints.append(f'{name} was not written')
    untabulated = [f'{folder}/{version}' for _, _, folder, version, *_ in pairs
                   if not (results / folder / version / 'cec_table.csv').exists()
                   and not (results / folder / version / 'mo_table.csv').exists()]
    if untabulated:
        complaints.append(f'{len(untabulated)} comparisons left no table: '
                          f'{untabulated[:4]}')
    if (tables / 'winners.csv').exists():
        win = pd.read_csv(tables / 'winners.csv')
        if win.empty:
            complaints.append('winners.csv has no rows')
        else:
            print('\n--- winners.csv, by host and design')
            print(win.groupby(['host', 'design'])['problems'].agg(['count', 'max'])
                  .to_string())
            ran = {row[4] for row in pairs}
            missing = sorted(ran - set(win['host']))
            if missing:
                complaints.append(f'these hosts ran and reached no table: {missing}')
    return complaints

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', type=int, default=2,
                    help='comparisons to keep per phase, each with its baseline')
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--budget', type=int, default=5000,
                    help='evaluations per run. Keep it above the largest '
                         'population the phases use, which is 30 x D')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--timeout', type=int, default=900,
                    help='seconds one cell may take before it counts as failed')
    ap.add_argument('--out', default=None,
                    help='where the miniature campaign is written '
                         '(default: a directory beside the results tree)')
    ap.add_argument('--keep', action='store_true',
                    help='leave the miniature campaign on disk instead of removing it')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    rows, pairs = plan(args.cells)
    rows = [shrink(r, args.runs, args.budget) for r in rows]
    out = pathlib.Path(args.out).expanduser() if args.out else \
        pathlib.Path(os.environ.get('DEAPSLEEP_RESULTS',
                                    str(ROOT / 'results'))).expanduser().parent \
        / 'deapsleep-preflight'

    if args.dry_run:
        for row in rows + pairs:
            for cmd in command(row):
                print(' '.join(cmd))
        return 0

    env = dict(os.environ, **SINGLE_THREADED)
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    env['DEAPSLEEP_RESULTS'] = str(out / 'results')
    env.setdefault('MPLBACKEND', 'Agg')

    print(f'{len(rows)} cells and {len(pairs)} comparisons, {args.runs} runs of '
          f'{args.budget} evaluations each -> {out}')
    started = time.time()
    failed = sweep(rows, env, args.jobs, args.timeout, 'the phases')
    failed += sweep(pairs, env, args.jobs, args.timeout, 'the comparisons')

    tables = out / 'tables'
    for step in ([sys.executable, str(HERE / 'collect.py'),
                  '--results', str(out / 'results'), '--out', str(tables)],
                 # before figures.py, which draws whatever table it finds: the scan
                 # reads no results, so two runs of one phase exercise the whole path
                 [sys.executable, str(HERE / 'substitution.py'), '--phase', 'estimator',
                  '--runs', '2', '--out', str(tables / 'substitution.csv')],
                 [sys.executable, str(HERE / 'figures.py'), '--tables', str(tables),
                  '--out', str(out / 'figures'), '--format', 'png']):
        print(f'\n--- {pathlib.Path(step[1]).name}')
        done = subprocess.run(step, cwd=ROOT, env=env, check=False,
                              capture_output=True, text=True)
        print('  ' + '\n  '.join((done.stdout or '').strip().splitlines()[-14:]))
        if step[1].endswith('collect.py'):
            print('  (collect.py audits the whole manifest, so every cell this '
                  'preflight did not run\n   counts as absent. That number is '
                  'expected here and means nothing.)')
        if done.returncode != 0:
            failed.append((['(collect)', '', '', pathlib.Path(step[1]).name],
                           (done.stderr or '').strip().splitlines()[-1:]))

    complaints = report(tables, pairs, out / 'results', out / 'figures')
    print(f'\n{len(rows) + len(pairs) - len(failed)} of {len(rows) + len(pairs)} '
          f'commands worked, in {(time.time() - started) / 60:.1f} min')
    for complaint in complaints:
        print(f'  PROBLEM  {complaint}')
    if not args.keep:
        shutil.rmtree(out, ignore_errors=True)
    elif complaints or failed:
        print(f'\nthe miniature campaign is in {out}')

    if failed or complaints:
        print('\nDo not submit the campaign until these are fixed.')
        return 1
    print('\npreflight passed: every phase runs, every comparison tabulates, '
          'every table and figure is written.')
    return 0

if __name__ == '__main__':
    sys.exit(main())