#!/usr/bin/env python3
# The runs of the re-evaluation of Ganci & Correia (2026) under the standard GA, out of
# their pickles and into files anyone can open, for the supplementary materials and for
# a data repository. It reads the cells where they are, so it runs on the cluster, like
# traces.py and paper_hv.py, and writes two folders:
#
#   supplementary/  small: copy it to campaign/paper-export/ on your machine and
#                   paper_supplementary.py puts it in the zip - the final result of every
#                   run, the configuration of every cell as the runner builds it, the
#                   problems' definitions, the software environment, and checks.txt;
#   dataset/        large: for the data repository - every run's logbook, generation by
#                   generation, the final archive of every multi-objective run and the
#                   best solution of every single-objective one, with the small files.
#
# A cell run again - the BBOB cells, with the offset kept out of the IPW correction -
# takes the place of the first run, as in paper_verdicts.py. checks.txt says whether the
# export reproduces the tables every comparison wrote and, with --reproduce, whether the
# code here regenerates the first run of a few cells bit for bit, and with which
# estimator on ZDT.

import argparse
import contextlib
import getpass
import gzip
import importlib.metadata
import json
import os
import pathlib
import pickle
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import deapsleep.main as d_  # noqa: E402
from deapsleep.main.compare import single_objective_optimum  # noqa: E402
from deapsleep.src.metrics.mo_metrics import diversity, igd  # noqa: E402
from deapsleep.src.metrics.so_metrics import CEC_ZERO  # noqa: E402
from utils.utils import ref_front  # noqa: E402
from cells.paper import paper_rows, variants  # noqa: E402

#: The two budgets of the standard GA: the protocol of each, and how the files name it.
BUDGETS = {'standard-fes': 'equal evaluations', 'standard-gens': 'equal generations'}
PROTOCOL = {'standard-fes': 'fes', 'standard-gens': 'gens'}
SLUG = {'standard-fes': 'equal-evaluations', 'standard-gens': 'equal-generations'}
#: Where the results of a budget may be, first as paper_verdicts.py names them.
NAMES = ('paper-results-{rerun}{combo}', 'deapsleep2-results-paper-{rerun}{combo}',
         'deapsleep2-results-{rerun}{combo}')
CELL_RE = re.compile(r'^ga_(?P<variant>.+)_D(?P<dim>\d+)$')
ORDER = [name for name, _, _ in variants()]
SEED = 42
#: The logbook's counters, and the statistics every run records (defaults.yaml).
INTS = ('gen', 'evals', 'nevals')
STATS = ('mean', 'std', 'min', 'max', 'med', 'q1', 'q3')
#: The settings of a cell worth a column of cells.csv; the rest is in cell_configurations.json.
SETTINGS = ('n_runs', 'seed', 'n_var', 'pop_size', 'ngen', 'budget', 'mate', 'eta_cx', 'cxpb',
            'mutate', 'eta_mut', 'mutpb', 'indpb', 'select', 'tournsize',
            'replacement_operator', 'indD_rate', 'indD_strg', 'indD_ipw', 'indD_cx',
            'indD_cx_mode', 'popD_rate', 'popD_strg', 'p_exempt', 'f_bias', 'hof', 'log_div')
#: The paper's estimator, as make_manifest.py's HT twins add it.
HT_FLAGS = '--indD_strg=substitute --indD_ipw=true'
#: f* of instance 1 of each BBOB function: the offset the reruns keep out of the 1/pi
#: correction (f_bias in the problem YAMLs, which an older checkout may lack).
F_BIAS = {'bbob-f2': -209.88, 'bbob-f10': -54.94, 'bbob-f16': 71.35, 'bbob-f17': -16.94,
          'bbob-f21': 40.78, 'bbob-f23': 6.87, 'bbob-f24': 102.61}
#: The cells --reproduce runs again by default: IDrop on ZDT, to tell which estimator ran
#: there; a BBOB cell run again with the offset; and a plain single-objective one.
REPRODUCE = (('standard-fes', 'zdt1', 'ga_idrop-i25_D10'),
             ('standard-fes', 'bbob-f16-1', 'ga_ipdrop2-i25-e75_D10'),
             ('standard-gens', 'rastrigin', 'ga_pdrop-p25_D10'))

# ------------------------------------------------------------------------------ finding

def locate(root: pathlib.Path, combo: str, rerun: bool, given) -> pathlib.Path:
    '''The folder holding a budget's cells, or its reruns.'''
    if given:
        path = pathlib.Path(given).expanduser()
        if not path.is_dir():
            raise SystemExit(f'no such folder: {path}')
        return path
    for name in NAMES:
        path = root / name.format(rerun='fbias-' if rerun else '', combo=combo)
        if path.is_dir():
            return path
    return None

def found_cells(original: pathlib.Path, rerun) -> dict:
    '''(folder, version) -> (path, source), a cell run again taking the place of the first.'''
    found = {}
    for where, source in ((original, 'original'), (rerun, 'rerun')):
        if where is None:
            continue
        for hof in sorted(where.glob('*/ga_*_D*/hof.pkl')):
            found[(hof.parent.parent.name, hof.parent.name)] = (str(hof.parent), source)
    return found

def design() -> dict:
    '''Every cell of the paper, as the manifest writes it: (combo, folder, version) -> row.'''
    return {(combo, row['folder'], row['version']): row for combo in BUDGETS
            for row in paper_rows('standard', PROTOCOL[combo])['paper']}

# ------------------------------------------------------------------------- cleaning up

ADDRESS = re.compile(r' at 0x[0-9a-fA-F]+')
HANDLE = re.compile(r', handle [0-9a-fA-F]+')
PATH = re.compile(r"(?:/home|/scratch|/work|/users|/Users|/data|/gpfs|/lustre|/mnt|/tmp|"
                  r"/storage|/project|/projects|/nfs|/net)/[^\s'\",)\]]*")

def anonymous(text: str) -> str:
    '''A text with no address, handle, path or user name in it.'''
    text = PATH.sub('<path>', HANDLE.sub('', ADDRESS.sub('', text)))
    user = getpass.getuser()
    return text.replace(user, '<user>') if user and len(user) > 2 else text

def plain(obj):
    '''A configuration value JSON can hold: callables by name, arrays as lists.'''
    if callable(obj):
        return getattr(obj, '__name__', repr(obj))
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return repr(obj)

# --------------------------------------------------------------------- one cell, one run

def load(path: pathlib.Path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def logbook_frame(logbook, columns: list) -> pd.DataFrame:
    '''One run's logbook as a table: the counters, each statistic per objective, the diversity.'''
    records = list(logbook)
    cols = {k: np.array([r[k] for r in records], dtype=np.int64) for k in INTS}
    for k in STATS:
        if k not in records[0]:
            continue
        arr = np.array([np.ravel(r[k]) for r in records], float)
        if arr.shape[1] == 1:
            cols[k] = arr[:, 0]
        else:
            cols.update({f'{k}_f{j + 1}': arr[:, j] for j in range(arr.shape[1])})
    if 'div' in records[0]:
        cols['div'] = np.array([r.get('div', np.nan) for r in records], float)
    return pd.DataFrame(cols).reindex(columns=columns)

def close(a: float, b: float) -> bool:
    return bool(a == b or np.isclose(a, b, rtol=1e-12, atol=0.0))

def stats_of(errors: np.ndarray) -> dict:
    '''What cec_table() reports of a cell: its best, worst, median and standard deviation.'''
    return {'Best': errors.min(), 'Worst': errors.max(), 'Median': float(np.median(errors)),
            'Std': errors.std()}

def matches(mine: dict, row: pd.Series) -> bool:
    return all(close(float(v), float(row[k])) for k, v in mine.items())

def export_group(task: dict) -> dict:
    '''Every cell of one budget, problem and size: per-run rows back, logbooks and archives to disk.'''
    combo, folder, dim, out = task['combo'], task['folder'], task['dim'], pathlib.Path(task['out'])
    multi = folder.startswith('zdt')
    budget = BUDGETS[combo]
    res = {'so': [], 'mo': [], 'best': [], 'cells': [], 'checks': [], 'errors': [],
           'problem': None, 'problem_mismatch': []}
    logs = out / 'dataset' / 'logbooks' / SLUG[combo] / f'{folder}_n{dim}.csv.gz'
    arch = out / 'dataset' / 'mo_archives' / SLUG[combo] / f'{folder}_n{dim}.csv.gz'
    logs.parent.mkdir(parents=True, exist_ok=True)
    arch.parent.mkdir(parents=True, exist_ok=True)
    base = None
    with contextlib.ExitStack() as stack:
        log_out = stack.enter_context(gzip.open(logs, 'wt', newline='', encoding='utf-8'))
        arch_out = (stack.enter_context(gzip.open(arch, 'wt', newline='', encoding='utf-8'))
                    if multi else None)
        heads = {'log': True, 'arch': True}
        for variant, path, source in task['members']:
            path = pathlib.Path(path)
            key = {'budget': budget, 'problem_id': folder, 'n': dim, 'config_id': variant}
            try:
                problem = load(path / 'problem_instance.pkl')
                hof = load(path / 'hof.pkl')
                loglist = load(path / 'log_list.pkl')
                runs = len(hof['best'])
                n_obj = int(getattr(problem, 'n_obj', 1))
                front = ref_front(problem)
                generations = [int(lg[-1]['gen']) for lg in loglist]
                evaluations = [int(e) for e in hof['evals']]
                logged = all('div' in (lg.header or lg[0]) for lg in loglist)
                res['cells'].append(dict(key, source=source, runs=runs, logbooks=len(loglist),
                                         diversity_logged=logged))

                definition = path / 'problem_dict.txt'
                if definition.exists():
                    text = anonymous(definition.read_text(encoding='utf-8'))
                    same = re.sub(r".*'use_dropout'.*\n?", '', text)
                    if res['problem'] is None:
                        res['problem'] = text
                    elif same != re.sub(r".*'use_dropout'.*\n?", '', res['problem']):
                        res['problem_mismatch'].append(variant)

                columns = list(INTS) + ([*STATS] if n_obj == 1 else
                                        [f'{k}_f{j + 1}' for k in STATS for j in range(n_obj)])
                columns.append('div')
                for run, lg in enumerate(loglist):
                    frame = logbook_frame(lg, columns)
                    frame.insert(0, 'run', run)
                    frame.insert(0, 'config_id', variant)
                    frame.to_csv(log_out, header=heads['log'], index=False, float_format='%.10g')
                    heads['log'] = False

                if multi:
                    order = np.argsort(front[:, 0], kind='stable')
                    ends = (front[order[0]], front[order[-1]])
                    spreads = []
                    for run, archive in enumerate(hof['best']):
                        F = np.array([ind.fitness.values for ind in archive], float)
                        F = F.reshape(-1, n_obj)
                        spread = float(diversity(F, ends)) if len(F) else np.nan
                        spreads.append(spread)
                        res['mo'].append(dict(key, run=run, seed=SEED + run, archive_size=len(F),
                                              spread=spread,
                                              igd=float(igd(F, front)) if len(F) else np.nan,
                                              evaluations=evaluations[run],
                                              generations=generations[run]))
                        points = pd.DataFrame(F, columns=[f'f{j + 1}' for j in range(n_obj)])
                        points.insert(0, 'run', run)
                        points.insert(0, 'config_id', variant)
                        points.to_csv(arch_out, header=heads['arch'], index=False,
                                      float_format='%.17g')
                        heads['arch'] = False
                    med = float(np.nanmedian(spreads))
                    if variant == 'base':
                        base = med
                    table = path / 'mo_table.csv'
                    if variant != 'base' and table.exists():
                        t = pd.read_csv(table, index_col=0)['Diversity']
                        res['checks'].append(dict(key, check='spread median = mo_table.csv',
                                                  ok=close(med, float(t.drop('Baseline').iloc[0]))))
                        if base is not None:
                            res['checks'].append(dict(
                                key, check='baseline spread median = mo_table.csv',
                                ok=close(base, float(t['Baseline']))))
                else:
                    targets = None if front is None else front.min(axis=0)
                    optimum = single_objective_optimum(problem, targets)
                    errors = []
                    for run, archive in enumerate(hof['best']):
                        first = next(iter(archive), None)
                        if first is None:
                            raise ValueError(f'run {run} reported no solution')
                        raw = float(np.ravel(getattr(first, 'f_raw', first.fitness.values))[0])
                        if optimum is None:
                            error = raw
                        else:
                            error = raw - optimum
                            error = 0.0 if error <= CEC_ZERO else error
                        errors.append(error)
                        res['so'].append(dict(key, run=run, seed=SEED + run, f_best=raw,
                                              error=error, evaluations=evaluations[run],
                                              generations=generations[run]))
                        res['best'].append(dict(key, run=run, error=error,
                                                **{f'x{j + 1}': float(v)
                                                   for j, v in enumerate(first)}))
                    mine = stats_of(np.asarray(errors, float))
                    if variant == 'base':
                        base = mine
                    own = path / 'run_table.csv'
                    if own.exists():
                        t = pd.read_csv(own, index_col=0)
                        res['checks'].append(dict(key, check='errors = run_table.csv',
                                                  ok=matches(mine, t.iloc[0])))
                    table = path / 'cec_table.csv'
                    if variant != 'base' and table.exists():
                        t = pd.read_csv(table, index_col=0)
                        res['checks'].append(dict(key, check='errors = cec_table.csv',
                                                  ok=matches(mine, t.drop('Baseline').iloc[0])))
                        if base is not None:
                            res['checks'].append(dict(key, check='baseline = cec_table.csv',
                                                      ok=matches(base, t.loc['Baseline'])))
                if runs != 30 or len(loglist) != runs:
                    res['checks'].append(dict(key, check='30 runs', ok=False))
            except Exception:
                res['errors'].append(f'{budget} {folder} n={dim} {variant} ({source}):\n'
                                     + traceback.format_exc(limit=4))
    return res

# ------------------------------------------------------------------------ the runs again

def rerun_flags(row: dict, source) -> str:
    '''The flag a BBOB cell run again adds to its command: the offset kept out of 1/pi.'''
    name = str(row['problem']).split('.')[-1]
    if source == 'rerun' and name in F_BIAS:
        return f'--f_bias={F_BIAS[name]}'
    return ''

def configuration(row: dict, extra: str = '') -> dict:
    '''The configuration of a cell as optimize.py builds it from run.sbatch's command.'''
    args = [f"--version={row['version']}", f"--n_runs={row['run']}",
            f"--budget={row['budget']}", f"--algorithm={row['host']}",
            f"--seed={row['seed']}", *str(row['extra'] or '').split(), *extra.split()]
    overrides = d_.parse_extra_args(args)
    mechanisms = [m for m in str(row['mech'] or '').split(',') if m]
    params = d_.load_internal(row['problem'], algorithm=overrides.get('algorithm'),
                              mechanisms=mechanisms, constraints=None)
    if overrides:
        d_.apply_overrides(params, overrides)
    return params

def setting(params: dict, name: str):
    base = params.get('base', {})
    for where in (base.get('evolparams', {}), base.get('initparams', {}), params):
        if name in where:
            value = where[name]
            return plain(value) if callable(value) or isinstance(value, np.generic) else value
    return None

def reproduce(row: dict, stored: pathlib.Path, extra: str = '') -> str:
    '''Run a cell's first run again, in a folder of its own, and say whether it is the stored one.'''
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, DEAPSLEEP_RESULTS=tmp, MPLBACKEND='Agg')
        cmd = [sys.executable, '-m', 'deapsleep.main.optimize', '--config', row['problem'], '-i',
               f"--version={row['version']}", '--n_runs=1', f"--budget={row['budget']}",
               f"--algorithm={row['host']}", f"--seed={row['seed']}"]
        if row['mech']:
            cmd += ['--mechanisms', row['mech']]
        cmd += str(row['extra'] or '').split() + extra.split()
        done = subprocess.run(cmd, cwd=HERE.parent, env=env, capture_output=True, text=True,
                              timeout=4 * 3600)
        if done.returncode:
            return 'could not run: ' + (done.stderr.strip().splitlines() or ['?'])[-1]
        new = load(pathlib.Path(tmp) / row['folder'] / row['version'] / 'log_list.pkl')[0]
    old = load(stored / 'log_list.pkl')[0]
    same = len(new) == len(old) and all(
        np.array_equal(np.ravel(a[k]), np.ravel(b[k]))
        for a, b in zip(new, old) for k in ('nevals', 'min'))
    return 'identical' if same else 'different'

# ------------------------------------------------------------------------------ writing

def environment() -> str:
    '''The interpreter and every installed package, the project itself left out.'''
    pkgs = sorted({(d.metadata['Name'], d.version) for d in importlib.metadata.distributions()
                   if d.metadata['Name'] and 'deapsleep' not in d.metadata['Name'].lower()},
                  key=lambda p: p[0].lower())
    return '\n'.join([f'Python {platform.python_version()} ({platform.python_implementation()})',
                      f'{platform.system()} {platform.machine()}', '',
                      *[f'{name}=={version}' for name, version in pkgs]]) + '\n'

def ranked(rows: list, extra=()) -> pd.DataFrame:
    '''Rows in the order of the paper: budget, problem, size, configuration, then the rest.'''
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    problems = list(dict.fromkeys(f for _, f, _ in design()))
    keys = {'_b': d.budget.map({b: i for i, b in enumerate(BUDGETS.values())}),
            '_p': d.problem_id.map({p: i for i, p in enumerate(problems)}),
            '_c': d.config_id.map({v: i for i, v in enumerate(ORDER)})}
    d = d.assign(**keys)
    return d.sort_values(['_b', '_p', 'n', '_c', *extra]).drop(columns=list(keys)).reset_index(
        drop=True)

DATASET_README = '''# Dataset

Run-level data of the paper *Effects of a Dropout-Inspired Operator On Evolutionary
Algorithms*: every run of the real-coded GA (15 single-objective functions) and of
NSGA-II (5 ZDT problems), with the baseline and 23 dropout configurations, at n = 10 and
n = 40 decision variables, 30 runs per configuration (run i uses seed 42 + i), under two
budgets: an equal number of function evaluations (200,200) and an equal number of
generations (1000 after the initial population). The Supplementary Materials of the paper
describe the problems, the configurations and every statistic computed from these data.

All files are CSV, compressed with gzip, with a header row. `config_id` names a
configuration: `base` is the baseline; `idrop`, `pdrop`, `ipdrop1`, `ipdrop2`, `ipdrop3`
the mechanisms, followed by their rates in percent (`i` r_i, `p` r_p, `e` r_pe); `-e` marks
the elitist forms, which run every rate at 0.25. `run` is 0-29, and runs with the same
index are paired across configurations.

- `logbooks/<budget>/<problem>_n<n>.csv.gz` - every run's logbook, one row per
  generation: `gen`; `evals`, the evaluations spent in that generation; `nevals`, the
  evaluations spent so far; the mean, standard deviation, minimum, maximum, median and
  first and third quartiles of the population's objective values (`mean` ... `q3`, per
  objective `_f1`, `_f2` on ZDT); `div`, the dimension-wise diversity of Eq. (9) of the
  paper, where it was recorded, empty otherwise.
- `mo_archives/<budget>/<problem>_n<n>.csv.gz` - the final archive of every
  multi-objective run, every non-dominated solution found: `f1`, `f2`.
- `so_best_solutions.csv.gz` - the best solution of every single-objective run: its
  error and its decision variables `x1` ... `xn`.
- `so_runs.csv.gz`, `mo_runs.csv.gz` - the final result of every run: the error of the
  best solution, f(x) - f* (errors below 1e-8 count as 0), or the archive's size, spread
  and IGD; the evaluations spent and the generations run.
- `cells.csv`, `cell_configurations.json` - the configuration of every cell as the
  experiment code builds it, and where its runs come from.
- `problems/` - the definition of every problem at each size; `environment.txt` - the
  software the runs used.
'''

def write_csv(d: pd.DataFrame, path: pathlib.Path, precision: str = '%.17g') -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, index=False, float_format=precision, lineterminator='\n')

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=os.environ.get('PAPER_RESULTS', '~'),
                    help='the folder holding paper-results-standard-<fes|gens> or '
                         'deapsleep2-results-paper-standard-<fes|gens>, and their reruns '
                         'with fbias- before standard')
    ap.add_argument('--fes', help='the equal-evaluations results, if not under --results')
    ap.add_argument('--gens', help='the equal-generations results, if not under --results')
    ap.add_argument('--fes-rerun', help='the BBOB cells of equal evaluations run again')
    ap.add_argument('--gens-rerun', help='the BBOB cells of equal generations run again')
    ap.add_argument('--out', default='~/paper-export')
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    ap.add_argument('--reproduce', action='store_true',
                    help='run the first run of a few cells again and compare it with the stored one')
    ap.add_argument('--limit', type=int, help='export only this many groups, to try it out')
    args = ap.parse_args()

    root = pathlib.Path(args.results).expanduser()
    out = pathlib.Path(args.out).expanduser()
    sup, data = out / 'supplementary', out / 'dataset'
    for d in (sup, data):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    rows = design()
    given = {'standard-fes': (args.fes, args.fes_rerun),
             'standard-gens': (args.gens, args.gens_rerun)}
    found, report = {}, []
    for combo, (orig, rerun) in given.items():
        o, r = locate(root, combo, False, orig), locate(root, combo, True, rerun)
        if o is None:
            raise SystemExit(f'no results for {combo} under {root}: pass --{PROTOCOL[combo]}')
        report.append(f'{BUDGETS[combo]}: {o}' + (f'\n  reruns: {r}' if r else
                                                  '\n  reruns: NONE FOUND - the BBOB cells of '
                                                  'I&PDrop2 and I&PDrop3 will be the first runs'))
        found[combo] = found_cells(o, r)
    print('\n'.join(report), flush=True)

    tasks, missing = {}, []
    for (combo, folder, version), row in rows.items():
        m = CELL_RE.match(version)
        cell = found[combo].get((folder, version))
        if cell is None:
            missing.append(f'{BUDGETS[combo]} {folder} {version}')
            continue
        tasks.setdefault((combo, folder, int(m['dim'])), []).append(
            (m['variant'], cell[0], cell[1]))
    work = [{'combo': c, 'folder': f, 'dim': n, 'out': str(out),
             'members': sorted(v, key=lambda x: ORDER.index(x[0]))}
            for (c, f, n), v in tasks.items()]
    if args.limit:
        work = work[:args.limit]
    print(f'{sum(len(w["members"]) for w in work)} cells in {len(work)} groups, '
          f'{len(missing)} missing; {args.jobs} workers', flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(export_group, w): w for w in work}
        for i, fut in enumerate(as_completed(futures), 1):
            w = futures[fut]
            try:
                results.append(fut.result())
            except Exception:
                results.append({'so': [], 'mo': [], 'best': [], 'cells': [], 'checks': [],
                                'problem': None, 'problem_mismatch': [],
                                'errors': [f'{w["combo"]} {w["folder"]} n={w["dim"]}:\n'
                                           + traceback.format_exc(limit=4)]})
            print(f'[{i}/{len(work)}] {BUDGETS[w["combo"]]} {w["folder"]} n={w["dim"]}',
                  flush=True)

    so = ranked([r for res in results for r in res['so']], ['run'])
    mo = ranked([r for res in results for r in res['mo']], ['run'])
    best = ranked([r for res in results for r in res['best']], ['run'])
    provenance = pd.DataFrame([r for res in results for r in res['cells']])
    checks = pd.DataFrame([r for res in results for r in res['checks']])
    errors = [e for res in results for e in res['errors']]

    problems = {}
    mismatch = []
    for res in results:
        if res['problem'] is None:
            continue
        keys = {(r['budget'], r['problem_id'], r['n']) for r in res['cells']}
        for _, p, n in keys:
            problems.setdefault((p, n), res['problem'])
        if res['problem_mismatch']:
            mismatch += [f'{b} {p} n={n}: {", ".join(res["problem_mismatch"])}'
                         for b, p, n in keys]

    cells, configs = [], {}
    for (combo, folder, version), row in rows.items():
        m = CELL_RE.match(version)
        cell = found[combo].get((folder, version))
        extra = rerun_flags(row, cell[1] if cell else None)
        entry = {'budget': BUDGETS[combo], 'problem_id': folder, 'n': int(m['dim']),
                 'config_id': m['variant'], 'mechanisms': row['mech'] or '',
                 'flags': ' '.join(f for f in (str(row['extra'] or ''), extra) if f)}
        try:
            params = configuration(row, extra)
            configs[f'{SLUG[combo]}/{folder}/{version}'] = params
            entry.update({('evaluation_budget' if k == 'budget' else k): setting(params, k)
                          for k in SETTINGS})
        except Exception as e:
            errors.append(f'configuration of {combo} {folder} {version}: {e!r}')
        cells.append(entry)
    cells = pd.DataFrame(cells)
    if not provenance.empty:
        cells = cells.merge(provenance, on=['budget', 'problem_id', 'n', 'config_id'], how='left')
    cells['source'] = cells.get('source', pd.Series(index=cells.index, dtype=object)).fillna(
        'missing')
    cells = ranked(cells.to_dict('records'))

    lines = ['Export checks', '=============', '', *report, '',
             f'cells exported: {len(provenance)} of {len(rows)}; missing: {len(missing)}',
             *[f'  missing: {m}' for m in missing]]
    if not provenance.empty:
        lines.append(f'cells from reruns: {int((provenance.source == "rerun").sum())}')
        for b, g in provenance.groupby('budget'):
            single = g[~g.problem_id.str.startswith('zdt')]
            multi = g[g.problem_id.str.startswith('zdt')]
            lines.append(f'diversity logged, {b}: {int(single.diversity_logged.sum())} of '
                         f'{len(single)} single-objective cells, {int(multi.diversity_logged.sum())}'
                         f' of {len(multi)} ZDT cells')
    lines.append('')
    if not checks.empty:
        for name, g in checks.groupby('check', sort=False):
            bad = g[~g.ok]
            lines.append(f'{name}: {len(g) - len(bad)} of {len(g)} cells agree')
            lines += [f'  DIFFERENT: {r.budget} {r.problem_id} n={r.n} {r.config_id}'
                      for r in bad.itertuples()]
    lines.append('problem definitions identical across configurations: '
                 + ('yes' if not mismatch else 'NO - ' + '; '.join(mismatch)))

    if args.reproduce:
        lines += ['', 'Runs regenerated by the code here (first run, seed 42):']
        for combo, folder, version in REPRODUCE:
            row = rows.get((combo, folder, version))
            cell = found.get(combo, {}).get((folder, version))
            if row is None or cell is None:
                lines.append(f'  {BUDGETS[combo]} {folder} {version}: not found')
                continue
            print(f'reproducing {BUDGETS[combo]} {folder} {version}', flush=True)
            extra = rerun_flags(row, cell[1])
            verdict = reproduce(row, pathlib.Path(cell[0]), extra)
            lines.append(f'  {BUDGETS[combo]} {folder} {version} ({cell[1]}), as configured'
                         + (f' ({extra})' if extra else '') + f': {verdict}')
            if folder.startswith('zdt') and 'idrop' in row['mech'] and verdict != 'identical':
                alt = reproduce(row, pathlib.Path(cell[0]), HT_FLAGS)
                lines.append(f'  {BUDGETS[combo]} {folder} {version}, with {HT_FLAGS}: {alt}')
    if errors:
        lines += ['', f'ERRORS ({len(errors)}):', *errors]

    for d in (sup, data):
        write_csv(so, d / 'so_runs.csv.gz')
        write_csv(mo, d / 'mo_runs.csv.gz')
        write_csv(cells, d / 'cells.csv')
        (d / 'cell_configurations.json').write_text(
            anonymous(json.dumps(configs, default=plain, indent=1, sort_keys=True)),
            encoding='utf-8')
        (d / 'environment.txt').write_text(environment(), encoding='utf-8')
        for (p, n), text in sorted(problems.items()):
            target = d / 'problems' / f'{p}_n{n}.txt'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding='utf-8')
    write_csv(best, data / 'so_best_solutions.csv.gz')
    (data / 'README.md').write_text(DATASET_README, encoding='utf-8')
    (sup / 'checks.txt').write_text(anonymous('\n'.join(lines)) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    print(f'\n-> {sup}\n-> {data}')
    return 1 if errors else 0

if __name__ == '__main__':
    raise SystemExit(main())
