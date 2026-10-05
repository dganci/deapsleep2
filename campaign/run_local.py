#!/usr/bin/env python3
import argparse
import concurrent.futures
import os
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = HERE / 'manifest'

SINGLE_THREADED = {
    'OMP_NUM_THREADS': '1',
    'OPENBLAS_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1',
    'PYTHONUNBUFFERED': '1',
}

def read_manifest(phase: str, manifest_dir=None):
    directory = pathlib.Path(manifest_dir) if manifest_dir else MANIFEST
    path = directory / f'{phase}.tsv'
    if not path.exists():
        available = sorted(p.stem for p in directory.glob('*.tsv'))
        raise SystemExit(
            f'No such phase: {phase} (looked for {path}).\n'
            f'Generate the manifests first:  python3 campaign/make_manifest.py\n'
            f'Available: {", ".join(available) if available else "none"}')
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(line.split('\t'))
    return rows

def parse_lines(spec: str, total: int):
    if not spec:
        return list(range(1, total + 1))
    wanted = []
    for part in spec.split(','):
        part = part.split('%')[0].strip()
        if not part or not re.fullmatch(r'\d+(-\d+)?', part):
            raise SystemExit(f'--lines {spec!r}: {part!r} is not a line or a '
                             f'range of lines')
        if '-' in part:
            lo, hi = part.split('-', 1)
            if int(hi) < int(lo):
                raise SystemExit(f'{part}: the range runs backwards')
            wanted.extend(range(int(lo), int(hi) + 1))
        else:
            wanted.append(int(part))
    out_of_range = [n for n in wanted if not 1 <= n <= total]
    if out_of_range:
        raise SystemExit(f'this phase has {total} lines; asked for '
                         f'{sorted(set(out_of_range))[:5]}')
    if not wanted:
        raise SystemExit(f'--lines {spec!r} selects no line at all')
    return wanted

def command(row):
    '''The command run.sbatch builds for this line.'''
    phase, problem, folder, version, host, mech, runs, budget, seed, extra = row[:10]
    mech = '' if mech == '-' else mech
    extra = '' if extra == '-' else extra
    tail = extra.split() if extra else []

    if phase == 'comparisons':
        return [
            [sys.executable, '-m', 'deapsleep.main.compare', '--config', problem,
             '-i', f'--version1={mech}', f'--version2={version}', *tail],
            [sys.executable, '-m', 'deapsleep.main.plot', '--problem', folder,
             '--version', version, '-i'],
        ]
    mechanisms = ['--mechanisms', mech] if mech else []
    return [[sys.executable, '-m', 'deapsleep.main.optimize', '--config', problem,
             '-i', f'--version={version}', f'--n_runs={runs}',
             f'--budget={budget}', f'--algorithm={host}', f'--seed={seed}',
             *mechanisms, *tail]]

def run_one(task, row, env, quiet):
    started = time.time()
    for cmd in command(row):
        done = subprocess.run(cmd, cwd=ROOT, env=env, check=False,
                              capture_output=quiet, text=True)
        if done.returncode != 0:
            tail = (done.stderr or done.stdout or '').strip().splitlines()[-6:]
            return task, row[3], False, time.time() - started, '\n      '.join(tail)
    return task, row[3], True, time.time() - started, ''

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phase', required=True)
    ap.add_argument('--manifest-dir', default=None, metavar='DIR',
                    help='read the phase from here rather than campaign/manifest '
                         '- where make_manifest.py --hosts writes a subset')
    ap.add_argument('--lines', default='', metavar='1-20',
                    help='the same range --array takes; default is all of them')
    ap.add_argument('--jobs', type=int, default=1,
                    help='cells at a time. Each is single-threaded, so this is '
                         'safe up to the number of cores')
    ap.add_argument('--results', default=None,
                    help='where results go (default: $DEAPSLEEP_RESULTS, or ./results)')
    ap.add_argument('--only-available', action='store_true',
                    help='comparisons only: keep the pairs whose two halves are '
                         'already in the results tree. A slice can then be '
                         'compared without working out which lines pair with '
                         'which, which is what the guides used to get wrong')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--estimate', action='store_true',
                    help='what this slice would cost, and stop')
    ap.add_argument('--quiet', action='store_true',
                    help='hide each cell output, print one line per cell instead')
    args = ap.parse_args()

    rows = read_manifest(args.phase, args.manifest_dir)
    wanted = parse_lines(args.lines, len(rows))

    if args.estimate:
        evals = sum(int(rows[n - 1][6]) * int(rows[n - 1][7]) for n in wanted)
        print(f'{len(wanted)} cells of {len(rows)}: '
              f'{evals:,} objective evaluations in total.')
        print('For wall clock, which needs the per-host throughput:  '
              'python3 campaign/make_manifest.py --estimate')
        return 0

    env = dict(os.environ, **SINGLE_THREADED)
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    if args.results:
        env['DEAPSLEEP_RESULTS'] = str(pathlib.Path(args.results).expanduser())
    env.setdefault('DEAPSLEEP_RESULTS', str(ROOT / 'results'))
    env.setdefault('MPLBACKEND', 'Agg')

    if args.only_available:
        if args.phase != 'comparisons':
            raise SystemExit('--only-available reads the two halves of a pair, so '
                             'it is for the comparisons phase.')
        results = pathlib.Path(env['DEAPSLEEP_RESULTS'])
        keep = [n for n in wanted
                if (results / rows[n - 1][2] / rows[n - 1][3] / 'hof.pkl').exists()
                and (results / rows[n - 1][2] / rows[n - 1][5] / 'hof.pkl').exists()]
        print(f'{len(keep)} of {len(wanted)} comparisons have both halves under '
              f'{results}')
        if not keep:
            raise SystemExit(
                'nothing to compare: no pair has both its versions there yet. Run '
                'the phases first, or point --results at the tree that has them.')
        wanted = keep

    if args.dry_run:
        for n in wanted:
            for cmd in command(rows[n - 1]):
                print(f'[{n}] ' + ' '.join(cmd))
        return 0

    print(f'{len(wanted)} cells of phase {args.phase}, '
          f'results -> {env["DEAPSLEEP_RESULTS"]}')
    started = time.time()
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, n, rows[n - 1], env, args.quiet)
                   for n in wanted]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            task, version, ok, took, why = future.result()
            mark = 'ok  ' if ok else 'FAIL'
            print(f'  {mark} [{task}] {version}  ({took:.0f}s)  {i}/{len(wanted)}',
                  flush=True)
            if not ok:
                failed.append((task, version, why))
                print(f'      {why}', flush=True)

    print(f'\n{len(wanted) - len(failed)} of {len(wanted)} in '
          f'{(time.time() - started) / 60:.1f} min')
    if failed:
        print('failed: --lines ' + ','.join(str(t) for t, _, _ in sorted(failed)))
        return 1
    return 0

if __name__ == '__main__':
    sys.exit(main())