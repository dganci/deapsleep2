#!/usr/bin/env python3
# The supplementary materials of the extension of Ganci & Correia (2026), as one zip
# that names no author: the figures and LaTeX tables paper_figures.py wrote, the same
# tables as a workbook, and the data behind them as CSV - every comparison of the
# standard GA and NSGA-II under both budgets, the error and exploration curves, the
# fronts and the hypervolume of every multi-objective run - with a README that says
# what each file holds. It only reads what paper_verdicts.py, paper_hv.py, paper_xpl.py,
# traces.py and paper_figures.py left in tables/, tables-paper-standard-*/ and paper/:
# run those again first if the results change.

import argparse
import pathlib
import re
import shutil
import tempfile
import zipfile

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
TOP = 'Supplementary_Materials'

#: The two budgets of the standard GA: their folders, and how the text names them.
BUDGETS = {'standard-fes': 'equal evaluations', 'standard-gens': 'equal generations'}
FAMILIES = {'idrop': 'IDrop', 'pdrop': 'PDrop', 'ipdrop1': 'I&PDrop1',
            'ipdrop2': 'I&PDrop2', 'ipdrop3': 'I&PDrop3'}
#: The rates each mechanism has, as the letters its configurations are named by.
HAS = {'base': '', 'idrop': 'i', 'pdrop': 'p', 'ipdrop1': 'ip', 'ipdrop2': 'ie',
       'ipdrop3': 'ipe'}
#: The elitist forms run every rate they have at its default.
ELITIST_RATE = 0.25
RATE_RE = re.compile(r'(?P<k>[ipe])(?P<v>\d+)')
WTL_RE = re.compile(r'(\d+)/(\d+)/(\d+)')
#: Every problem in the order of the paper's tables: its name and, if single-objective, f*.
PROBLEMS = {
    'ackley': ('Ackley', '0'), 'ackley_shifted': ('Ackley (shifted)', '0'),
    'griewank': ('Griewank', '0'), 'griewank_shifted': ('Griewank (shifted)', '0'),
    'rastrigin': ('Rastrigin', '0'), 'rastrigin_shifted': ('Rastrigin (shifted)', '0'),
    'rosenbrock': ('Rosenbrock', '0'),
    'schwefel': ('Schwefel', '1.27e-5 n (error measured from 0)'),
    'bbob-f2-1': ('BBOB f2 (separable Ellipsoid)', '-209.88'),
    'bbob-f10-1': ('BBOB f10 (Ellipsoid)', '-54.94'),
    'bbob-f16-1': ('BBOB f16 (Weierstrass)', '71.35'),
    'bbob-f17-1': ('BBOB f17 (Schaffer F7, condition 10)', '-16.94'),
    'bbob-f21-1': ('BBOB f21 (Gallagher 101 peaks)', '40.78'),
    'bbob-f23-1': ('BBOB f23 (Katsuura)', '6.87'),
    'bbob-f24-1': ('BBOB f24 (Lunacek bi-Rastrigin)', '102.61'),
    **{f'zdt{k}': (f'ZDT{k}', '') for k in (1, 2, 3, 4, 6)}}
SHIFTED = ('ackley', 'griewank', 'rastrigin')
MO_METRICS = {'igd': 'IGD', 'hv': 'HV', 'spread': 'Spread'}

#: The paper's figures, by the names paper_figures.py gives them, and their names here.
FIGURES = {
    'main': {'idrop.pdf': 'Fig01a_IDrop.pdf', 'idrop.png': 'Fig01a_IDrop.png',
             'pdrop.pdf': 'Fig01b_PDrop.pdf', 'pdrop.png': 'Fig01b_PDrop.png',
             'paper_verdicts.pdf': 'Fig02_verdicts.pdf',
             'paper_trajectories.pdf': 'Fig03_trajectories.pdf',
             'paper_exploration.pdf': 'Fig04_exploration.pdf',
             'paper_exploration_vs_error.pdf': 'Fig05_exploration_vs_error.pdf',
             'paper_fronts.pdf': 'Fig06_fronts.pdf',
             'paper_mo_tradeoff.pdf': 'Fig07_mo_tradeoff.pdf'},
    'supplementary': {'paper_trajectories_D10.pdf': 'FigS1_trajectories_n10.pdf',
                      'paper_trajectories_D40.pdf': 'FigS2_trajectories_n40.pdf',
                      'paper_xpl_xpt.pdf': 'FigS3_xpl_xpt_n40.pdf'}}
#: The paper's LaTeX tables, and their names here.
TABLES = {'settings.tex': 'Table1_settings.tex', 'wtl_single.tex': 'Table2_wtl_single.tex',
          'wins.tex': 'Table3_wins_single.tex', 'exploration.tex': 'Table4_exploration.tex',
          'shifted.tex': 'Table5_shifted.tex', 'wtl_mo.tex': 'Table6_wtl_mo.tex',
          'wins_mo.tex': 'TableS1_wins_mo.tex'}

# ----------------------------------------------------------------------------- names

def family(variant: str) -> str:
    return variant.split('-')[0]

def named_rates(variant: str) -> dict:
    '''The rates a configuration is named by: i, p and e for r_i, r_p and r_pe.'''
    if variant == 'base':
        return {}
    return {m['k']: int(m['v']) / 100 for m in RATE_RE.finditer(variant.split('-', 1)[1])}

def label(variant: str) -> str:
    '''A configuration as the paper names it.'''
    if variant == 'base':
        return 'Baseline'
    if variant.endswith('-e'):
        return f'{FAMILIES[family(variant)]} (elitist)'
    r = named_rates(variant)
    return f'{FAMILIES[family(variant)]} (' + ', '.join(
        f'{r[k]:.2f}' for k in 'ipe' if k in r) + ')'

def order(variants) -> list:
    '''The baseline, then the configurations in the order of the paper's tables.'''
    variants = set(variants)
    rest = sorted(variants - {'base'},
                  key=lambda v: (list(FAMILIES).index(family(v)), v.endswith('-e'), v))
    return (['base'] if 'base' in variants else []) + rest

def configuration(variant: str) -> dict:
    '''What a configuration is: its mechanism, its three rates and whether it is elitist.'''
    fam, r = family(variant), named_rates(variant)
    rate = {k: (r.get(k, ELITIST_RATE) if k in HAS[fam] else np.nan) for k in 'ipe'}
    return {'mechanism': 'Baseline' if fam == 'base' else FAMILIES[fam],
            'r_i': rate['i'], 'r_p': rate['p'], 'r_pe': rate['e'],
            'elitist_form': variant.endswith('-e')}

def labelled(d: pd.DataFrame, problem: str) -> pd.DataFrame:
    '''A table with the problem's name beside its id and the configuration's beside its id.'''
    d = d.copy()
    d.insert(d.columns.get_loc('problem_id') + 1, problem,
             d.problem_id.map(lambda p: PROBLEMS[p][0]))
    names = {v: label(v) for v in d.config_id.unique() if v != 'reference'}
    names['reference'] = 'True Pareto front (sample)'
    d.insert(d.columns.get_loc('config_id') + 1, 'configuration', d.config_id.map(names))
    return d

def described(d: pd.DataFrame, problem: str) -> pd.DataFrame:
    '''As labelled, with the mechanism and the rates of each configuration as columns of their own.'''
    d = labelled(d, problem)
    info = {v: configuration(v) for v in d.config_id.unique()}
    at = d.columns.get_loc('configuration') + 1
    for j, c in enumerate(('mechanism', 'r_i', 'r_p', 'r_pe', 'elitist_form')):
        d.insert(at + j, c, d.config_id.map(lambda v: info[v][c]))
    return d

def ranked(d: pd.DataFrame, by: list) -> pd.DataFrame:
    '''Rows in the order of the paper's tables - budget, problem, metric, configuration - and the rest of by as it is.'''
    configs = [v for v in d.config_id.unique() if v != 'reference'] if 'config_id' in d else []
    rank = {'budget': list(BUDGETS.values()), 'problem_id': list(PROBLEMS),
            'metric': list(MO_METRICS.values()) + list(MO_METRICS),
            'config_id': ['reference', *order(configs)]}
    keys = {f'_{c}': (d[c].map({k: i for i, k in enumerate(rank[c])}) if c in rank else d[c])
            for c in by}
    out = d.assign(**keys, _row=np.arange(len(d)))
    return out.sort_values([*keys, '_row']).drop(columns=[*keys, '_row']).reset_index(drop=True)

# ------------------------------------------------------------------------------ data

def comparisons(root: pathlib.Path) -> pd.DataFrame:
    '''Every verdict of the paper, under the standard GA and both budgets, with the change of the median.'''
    v = pd.read_csv(root / 'tables' / 'paper_verdicts.csv')
    v = v[v.combo.isin(BUDGETS)].copy()
    v['budget'] = v.combo.map(BUDGETS)
    ratio = v['median'] / v.base_median
    v['delta_pct'] = np.where(v.metric == 'hv', 100 * (ratio - 1), 100 * (1 - ratio))
    return v.rename(columns={'problem': 'problem_id', 'dim': 'n', 'variant': 'config_id',
                             'p': 'p_adj', **{f'base_{s}': f'baseline_{s}'
                                              for s in ('median', 'best', 'worst', 'std')}})

def so_results(v: pd.DataFrame) -> pd.DataFrame:
    cols = ['budget', 'problem_id', 'n', 'config_id', 'median', 'baseline_median', 'delta_pct',
            'best', 'baseline_best', 'worst', 'baseline_worst', 'std', 'baseline_std', 'a12',
            'p_adj', 'verdict']
    d = v[v.metric == 'error'][cols]
    return described(ranked(d, ['budget', 'problem_id', 'n', 'config_id']), 'function')

def mo_results(v: pd.DataFrame) -> pd.DataFrame:
    cols = ['budget', 'problem_id', 'n', 'metric', 'config_id', 'median', 'baseline_median',
            'delta_pct', 'a12', 'p_adj', 'verdict']
    d = v[v.metric.isin(list(MO_METRICS))][cols].copy()
    d['metric'] = d.metric.map(MO_METRICS)
    return described(ranked(d, ['budget', 'problem_id', 'n', 'metric', 'config_id']), 'problem')

def per_budget(root: pathlib.Path, name: str) -> pd.DataFrame:
    '''One table of tables-paper-standard-<budget>, both budgets one after the other.'''
    return pd.concat([pd.read_csv(root / f'tables-paper-{combo}' / name).assign(budget=b)
                      for combo, b in BUDGETS.items()], ignore_index=True)

RUN_KEYS = ['budget', 'problem_id', 'n', 'config_id', 'run']
CELL_KEYS = RUN_KEYS[:-1]

def export_folder(path: pathlib.Path):
    '''Where paper_export.py's supplementary/ was copied, as it is or one level up; None if nowhere.'''
    for where in (path, path / 'supplementary'):
        if (where / 'so_runs.csv.gz').exists():
            return where
    return None

def mo_runs(root: pathlib.Path, export=None) -> tuple:
    '''The hypervolume at each reference point and the IGD of every multi-objective run, and
    from the export its spread, archive and cost; with what disagrees with the paper.'''
    r = per_budget(root, 'paper_hv_runs.csv')
    r['config_id'] = r.config.replace({'baseline': 'base'})
    r['seed'] = 42 + r.run
    r = r.rename(columns={'problem': 'problem_id', 'dim': 'n', 'hv_1.1': 'hv_r1.1',
                          'hv_1.5': 'hv_r1.5'})
    r = r[[*RUN_KEYS, 'seed', 'hv', 'hv_r1.1', 'hv_r1.5', 'igd']]
    problems = []
    if export is not None:
        e = pd.read_csv(export / 'mo_runs.csv.gz')
        e = e[[*RUN_KEYS, 'spread', 'archive_size', 'evaluations', 'generations', 'igd']]
        r = r.merge(e.rename(columns={'igd': 'igd_export'}), on=RUN_KEYS, how='left',
                    validate='one_to_one')
        if r.spread.isna().any():
            problems.append(f'{int(r.spread.isna().sum())} multi-objective runs are not in '
                            'the export')
        far = ~np.isclose(r.igd, r.igd_export, rtol=1e-9, atol=0.0)
        problems += [f'IGD of {" ".join(map(str, k))} differs from paper_hv_runs.csv'
                     for k in r.loc[far & r.igd_export.notna(), RUN_KEYS].itertuples(index=False)]
        r = r.drop(columns='igd_export')
    return labelled(ranked(r, RUN_KEYS), 'problem'), problems

def so_runs(export: pathlib.Path) -> pd.DataFrame:
    '''The error of the best solution of every single-objective run, from the export.'''
    s = pd.read_csv(export / 'so_runs.csv.gz')
    s = s[[*RUN_KEYS, 'seed', 'f_best', 'error', 'evaluations', 'generations']]
    return labelled(ranked(s, RUN_KEYS), 'function')

def check_runs(runs: pd.DataFrame, so: pd.DataFrame, mo_run: pd.DataFrame,
               mo: pd.DataFrame) -> list:
    '''The cells whose runs do not give the paper's median, best, worst and std, or spread.'''
    problems = []
    got = runs.groupby(CELL_KEYS).error.agg(median='median', best='min', worst='max',
                                             std=lambda e: e.std(ddof=0), runs='size')
    stats = ['median', 'best', 'worst', 'std']
    method = so.set_index(CELL_KEYS)[stats]
    base = so.drop_duplicates(CELL_KEYS[:3]).set_index(CELL_KEYS[:3])[
        [f'baseline_{s}' for s in stats]].set_axis(stats, axis=1)
    for key, row in got.iterrows():
        ref = base.loc[key[:3]] if key[3] == 'base' else method.loc[key]
        if row.runs != 30 or not np.allclose(row[stats].to_numpy(float), ref.to_numpy(float),
                                             rtol=1e-9, atol=0.0):
            problems.append(f'errors of {" ".join(map(str, key))} differ from the paper')
    expected = set(method.index) | {(*k, 'base') for k in base.index}
    problems += [f'no runs of {" ".join(map(str, k))}' for k in sorted(expected - set(got.index))]
    spread = mo[mo.metric == 'Spread']
    method = spread.set_index(CELL_KEYS)['median']
    base = spread.drop_duplicates(CELL_KEYS[:3]).set_index(CELL_KEYS[:3]).baseline_median
    for key, value in mo_run.groupby(CELL_KEYS).spread.median().items():
        ref = base.loc[key[:3]] if key[3] == 'base' else method.loc[key]
        if not np.isclose(value, ref, rtol=1e-9, atol=0.0):
            problems.append(f'spread of {" ".join(map(str, key))} differs from the paper')
    return problems

def experiment_cells(export: pathlib.Path) -> pd.DataFrame:
    '''The configuration and provenance of every cell, from the export.'''
    cells = pd.read_csv(export / 'cells.csv')
    # a budget of evaluations alone stops a run, so ngen does not bind there; the cells of
    # equal generations have no budget
    by_budget = cells['evaluation_budget'].fillna(0) > 0
    cells['ngen'] = cells['ngen'].where(~by_budget)
    cells['evaluation_budget'] = cells['evaluation_budget'].where(by_budget)
    return labelled(ranked(cells, CELL_KEYS), 'problem')

def mo_reference_points(root: pathlib.Path) -> pd.DataFrame:
    '''The medians of the hypervolume at each reference point and of IGD, with their tests.'''
    h = per_budget(root, 'paper_hv.csv')
    h['config_id'] = h.config.replace({'baseline': 'base'})
    names = {}
    for metric, short in (('hv', 'hv'), ('hv_1.1', 'hv_r1.1'), ('hv_1.5', 'hv_r1.5'),
                          ('igd', 'igd')):
        names.update({metric: f'{short}_median', f'p_{metric}': f'{short}_p_adj',
                      f'verdict_{metric}': f'{short}_verdict'})
    h = h.rename(columns={'problem': 'problem_id', 'dim': 'n', **names})
    tested = [c for c in names.values() if not c.endswith('_median')]
    h.loc[h.config_id == 'base', tested] = np.nan
    cols = ['budget', 'problem_id', 'n', 'config_id',
            *[f'{s}_{k}' for s in ('hv', 'hv_r1.1', 'hv_r1.5', 'igd')
              for k in ('median', 'p_adj', 'verdict')]]
    return labelled(ranked(h[cols], ['budget', 'problem_id', 'n', 'config_id']), 'problem')

def mo_fronts(root: pathlib.Path) -> pd.DataFrame:
    '''The front of the median-IGD run of every configuration, and the true front.'''
    f = per_budget(root, 'fronts.csv').rename(columns={'problem': 'problem_id', 'dim': 'n',
                                                       'method': 'config_id', 'igd': 'run_igd'})
    f['run'] = f.run.astype('Int64')
    cols = ['budget', 'problem_id', 'n', 'config_id', 'run', 'run_igd', 'f1', 'f2']
    return labelled(ranked(f[cols], ['budget', 'problem_id', 'n', 'config_id']), 'problem')

def so_trajectories(root: pathlib.Path) -> pd.DataFrame:
    '''The error curves of every single-objective cell, a cell run again replacing the first run.'''
    key = ['problem', 'dim', 'method']
    frames = []
    for combo, b in BUDGETS.items():
        folder = root / f'tables-paper-{combo}'
        t = pd.read_csv(folder / 'traces.csv')
        rerun = folder / 'traces_fbias.csv'
        if rerun.exists():
            new = pd.read_csv(rerun).merge(t[key].drop_duplicates(), on=key)
            kept = t.merge(new[key].drop_duplicates(), on=key, how='left', indicator=True)
            t = pd.concat([kept[kept['_merge'] == 'left_only'].drop(columns='_merge'), new],
                          ignore_index=True)
        frames.append(t.assign(budget=b))
    t = pd.concat(frames, ignore_index=True).rename(columns={
        'problem': 'problem_id', 'dim': 'n', 'method': 'config_id', 'median': 'error_median',
        'q1': 'error_q1', 'q3': 'error_q3'})
    cols = ['budget', 'problem_id', 'n', 'config_id', 'evals', 'error_median', 'error_q1',
            'error_q3']
    return labelled(ranked(t[cols], ['budget', 'problem_id', 'n', 'config_id', 'evals']),
                    'function')

def exploration_curves(path: pathlib.Path, multi: bool) -> pd.DataFrame:
    '''XPL% against the evaluations: the single-objective functions, or ZDT.'''
    x = pd.read_csv(path)
    x = x[x.problem.str.startswith('zdt') == multi].rename(columns={
        'problem': 'problem_id', 'dim': 'n', 'variant': 'config_id', 'xpl': 'xpl_median'})
    cols = ['problem_id', 'n', 'config_id', 'evals', 'xpl_median', 'xpl_q1', 'xpl_q3']
    return labelled(ranked(x[cols], ['problem_id', 'n', 'config_id', 'evals']),
                    'problem' if multi else 'function')

def exploration_summary(root: pathlib.Path, so: pd.DataFrame) -> pd.DataFrame:
    '''Per function, size and configuration: the exploration of Table 4 and the coordinates of Fig. 5.'''
    s = pd.read_csv(root / 'tables' / 'paper_exploration_stats.csv').rename(columns={
        'problem': 'problem_id', 'dim': 'n', 'variant': 'config_id', 'late_xpl':
        'mean_xpl_second_half', 'evals_to_5': 'evals_to_xpl_5pct', 'rho': 'spearman_rho'})
    where = list(zip(s.problem_id, s.n))
    base = s[s.config_id == 'base'].set_index(['problem_id', 'n']).mean_xpl
    s['added_mean_xpl'] = s.mean_xpl.to_numpy() - base.reindex(where).to_numpy()
    fes = so[so.budget == BUDGETS['standard-fes']].set_index(['problem_id', 'n', 'config_id'])
    ratio = (fes['median'] / fes.baseline_median).reindex(
        list(zip(s.problem_id, s.n, s.config_id))).to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        log = np.where(s.config_id == 'base', 0.0, np.log10(np.where(ratio > 0, ratio, np.nan)))
    s['log10_median_error_ratio'] = log
    cols = ['problem_id', 'n', 'config_id', 'mean_xpl', 'mean_xpl_second_half',
            'evals_to_xpl_5pct', 'added_mean_xpl', 'log10_median_error_ratio', 'spearman_rho']
    return labelled(ranked(s[cols], ['problem_id', 'n', 'config_id']), 'function')

# -------------------------------------------------------------------- the paper's tables

def wtl(s: pd.Series) -> str:
    w, t, l = ((s == k).sum() for k in ('win', 'tie', 'loss'))
    return f'{w}/{t}/{l}'

def budget_groups(first: int, width: int) -> list:
    return [(b.capitalize(), first + width * i, first + width * (i + 1) - 1)
            for i, b in enumerate(BUDGETS.values())]

def table2(v: pd.DataFrame) -> tuple:
    d = v[v.metric == 'error']
    cells = d.groupby(['config_id', 'budget', 'n']).verdict.apply(wtl)
    total = d.problem_id.nunique()
    rows = [[label(c), *(cells[(c, b, n)] for b in BUDGETS.values() for n in (10, 40))]
            for c in order(d.config_id.unique())]
    return [budget_groups(2, 2)], ['Configuration', *[f'n = {n} (/{total})'
                                                      for n in (10, 40)] * 2], rows

def table5(v: pd.DataFrame) -> tuple:
    d = v[v.metric == 'error']
    cells = d.groupby(['problem_id', 'budget', 'n']).verdict.apply(wtl)
    total = d.config_id.nunique()
    rows = [[PROBLEMS[p][0], *(cells[(p, b, n)] for b in BUDGETS.values() for n in (10, 40))]
            for f in SHIFTED for p in (f, f'{f}_shifted')]
    return [budget_groups(2, 2)], ['Function', *[f'n = {n} (/{total})'
                                                 for n in (10, 40)] * 2], rows

def table6(v: pd.DataFrame) -> tuple:
    d = v[v.metric.isin(list(MO_METRICS))]
    cells = d.groupby(['config_id', 'metric', 'budget', 'n']).verdict.apply(wtl)
    total = d.problem_id.nunique()
    rows = [[label(c), *(cells[(c, m, b, n)] for m in MO_METRICS for b in BUDGETS.values()
                         for n in (10, 40))] for c in order(d.config_id.unique())]
    groups = [[(name, 2 + 4 * i, 5 + 4 * i) for i, name in enumerate(MO_METRICS.values())],
              [g for i in range(len(MO_METRICS)) for g in budget_groups(2 + 4 * i, 2)]]
    return groups, ['Configuration', *[f'n = {n} (/{total})' for n in (10, 40)] * 6], rows

def win_sections(v: pd.DataFrame, metrics: list) -> list:
    '''Each problem, size and metric with a win, and the configurations winning there under either budget.'''
    w = v[v.metric.isin(metrics) & (v.verdict == 'win')]
    keys = sorted({(p, n, m) for p, n, m in zip(w.problem_id, w.n, w.metric)},
                  key=lambda k: (list(PROBLEMS).index(k[0]), k[1], metrics.index(k[2])))
    return [(k, order(set(w[(w.problem_id == k[0]) & (w.n == k[1])
                            & (w.metric == k[2])].config_id))) for k in keys]

def table3(v: pd.DataFrame) -> tuple:
    d = v.set_index(['budget', 'problem_id', 'n', 'metric', 'config_id']).sort_index()
    rows = []
    for (p, n, m), winners in win_sections(v, ['error']):
        f_star = PROBLEMS[p][1]
        head = [PROBLEMS[p][0], float(f_star) if re.fullmatch(r'-?[\d.]+', f_star) else f_star, n]
        rows.append(head + ['Baseline'] + [x for b in BUDGETS.values() for x in (
            d.loc[(b, p, n, m)].baseline_median.iloc[0], None, None, None, None)])
        for c in winners:
            rows.append(head + [label(c)] + [x for b in BUDGETS.values()
                                             for r in [d.loc[(b, p, n, m, c)]]
                                             for x in (r['median'], r.delta_pct, r.a12, r.p_adj,
                                                       r.verdict)])
    header = ['Function', 'f*', 'n', 'Configuration',
              *['Median error', 'Δ%', 'A12', 'p (adj.)', 'Verdict'] * 2]
    return [budget_groups(5, 5)], header, rows

def table_s1(v: pd.DataFrame) -> tuple:
    d = v.set_index(['budget', 'problem_id', 'n', 'metric', 'config_id']).sort_index()
    igd = v[v.metric == 'igd'].set_index(['budget', 'problem_id', 'n', 'config_id']).sort_index()
    rows = []
    for (p, n, m), winners in win_sections(v, ['spread', 'hv']):
        head = [PROBLEMS[p][0], n, MO_METRICS[m]]
        rows.append(head + ['Baseline'] + [x for b in BUDGETS.values() for x in (
            d.loc[(b, p, n, m)].baseline_median.iloc[0], None, None,
            igd.loc[(b, p, n)].baseline_median.iloc[0], None)])
        for c in winners:
            rows.append(head + [label(c)] + [x for b in BUDGETS.values()
                                             for r in [d.loc[(b, p, n, m, c)]]
                                             for x in (r['median'], r.delta_pct, r.p_adj,
                                                       igd.loc[(b, p, n, c), 'median'],
                                                       r.verdict)])
    header = ['Problem', 'n', 'Metric', 'Configuration',
              *['Median', 'Δ%', 'p (adj.)', 'IGD (median)', 'Verdict'] * 2]
    return [budget_groups(5, 5)], header, rows

def table4(s: pd.DataFrame) -> tuple:
    mean = s.groupby(['config_id', 'n']).mean_xpl
    med, lo, hi = mean.median(), mean.min(), mean.max()
    rows = [[label(c), *(x[(c, n)] for n in (10, 40) for x in (med, lo, hi))]
            for c in order(s.config_id.unique())]
    return ([[('n = 10', 2, 4), ('n = 40', 5, 7)]],
            ['Configuration', *['Median', 'Min', 'Max'] * 2], rows)

#: Table 1, as the manuscript prints it.
SETTINGS = [
    ('# runs', '30', '30'),
    ('Budget [a]', '1,000 generations, or 200,200 evaluations', None),
    ('Dimensionality (n)', '10, 40', None),
    ('Random seed', '42 (+1 at each subsequent run)', None),
    ('Population size (N)', '200', None),
    ('Crossover operator', 'SBX-Bounded [b] (η_c = 20) [c]', None),
    ('Crossover rate', '0.9', None),
    ('Mutation operator', 'Polynomial Bounded Mutation (η_m = 20) [c]', None),
    ('Mutation rate per individual', '1.0', None),
    ('Mutation rate per gene', '1/n', None),
    ('Selection operator', 'Tournament Selection (size = 2)', 'Crowded Tournament Selection [d]'),
    ('Replacement operator', 'μ + λ [e]', 'NSGA-II survival [d]'),
    ('Dropout rates (r_i, r_p, r_pe)', '{0.25, 0.75}; elitist variants: 0.25', None)]
SETTINGS_NOTES = [
    '[a] The two budgets are applied separately; 200,200 is the number of evaluations the '
    'baseline spends in 1000 generations after the initial population.',
    '[b] Simulated Binary Crossover (Deb and Agrawal 1995).',
    '[c] η_c and η_m are the distribution indexes, which control how far offspring move from '
    'their parents after crossover and mutation, respectively. Higher values indicate higher '
    'similarity after variation. Rates and indexes are those of real-coded NSGA-II (Deb et al. 2002).',
    '[d] Non-dominated Sorting Genetic Algorithm II (Deb et al. 2002): binary tournament on rank '
    'and crowding distance; survival by non-dominated sorting and crowding.',
    '[e] A replacement strategy consisting in selecting the best from parents (μ) and offspring (λ).']

# ------------------------------------------------------------------------- the workbook

SCI, PCT, P = '0.000E+00', '0.0', '0.0E+00'
#: The display format of each column of a data sheet, by its name.
FORMATS = {**{c: SCI for c in ('median', 'baseline_median', 'best', 'baseline_best', 'worst',
                               'baseline_worst', 'std', 'baseline_std', 'hv_median',
                               'hv_r1.1_median', 'hv_r1.5_median', 'igd_median')},
           **{c: P for c in ('p_adj', 'hv_p_adj', 'hv_r1.1_p_adj', 'hv_r1.5_p_adj',
                             'igd_p_adj')},
           **{c: '0.00' for c in ('a12', 'r_i', 'r_p', 'r_pe', 'mean_xpl',
                                  'mean_xpl_second_half', 'added_mean_xpl', 'spearman_rho')},
           'delta_pct': PCT, 'evals_to_xpl_5pct': '#,##0', 'log10_median_error_ratio': '0.000'}

class Book:
    '''A workbook of plain sheets: a caption, grouped headers, rows, number formats.'''

    def __init__(self):
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Alignment, Font
        except ImportError as e:  # pragma: no cover
            raise SystemExit('the workbook needs openpyxl: pip install openpyxl') from e
        self.wb, self.Alignment, self.Font = Workbook(), Alignment, Font
        self.wb.remove(self.wb.active)

    def add(self, name: str, caption: str, groups: list, header: list, rows: list,
            formats: dict = None, notes: list = (), filters: bool = False):
        from openpyxl.utils import get_column_letter
        ws = self.wb.create_sheet(name)
        ws.cell(1, 1, caption).font = self.Font(bold=True)
        r = 3
        for level in groups:
            for text, first, last in level:
                c = ws.cell(r, first, text)
                c.font, c.alignment = self.Font(bold=True), self.Alignment(horizontal='center')
                if last > first:
                    ws.merge_cells(start_row=r, start_column=first, end_row=r, end_column=last)
            r += 1
        for j, h in enumerate(header, 1):
            c = ws.cell(r, j, h)
            c.font = self.Font(bold=True)
            c.alignment = self.Alignment(horizontal='center', vertical='bottom', wrap_text=True)
        top, widths = r, [len(str(h)) for h in header]
        for row in rows:
            r += 1
            for j, x in enumerate(row, 1):
                if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA:
                    continue
                if isinstance(x, np.generic):
                    x = x.item()
                c = ws.cell(r, j, x)
                if isinstance(x, str):
                    widths[j - 1] = max(widths[j - 1], len(x))
                    m = WTL_RE.fullmatch(x)
                    if m and int(m[1]) > int(m[3]):
                        c.font = self.Font(bold=True)
                elif not isinstance(x, bool):
                    widths[j - 1] = max(widths[j - 1], 10)
                    if formats and formats.get(j):
                        c.number_format = formats[j]
        for note in notes:
            r += 1
            ws.cell(r + 1, 1, note)
        for j, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(j)].width = min(w + 2, 42)
        ws.freeze_panes = ws.cell(top + 1, 2)
        if filters:
            ws.auto_filter.ref = f'A{top}:{get_column_letter(len(header))}{top + len(rows)}'

    def data(self, name: str, caption: str, d: pd.DataFrame):
        '''A data table as a sheet, each column formatted by its name.'''
        formats = {j: FORMATS.get(c) for j, c in enumerate(d.columns, 1)}
        rows = d.astype(object).where(d.notna(), None).values.tolist()
        self.add(name, caption, [], list(d.columns), rows, formats, filters=True)

    def save(self, path: pathlib.Path):
        self.wb.save(path)

def workbook(v: pd.DataFrame, so: pd.DataFrame, mo: pd.DataFrame, refs: pd.DataFrame,
             summary: pd.DataFrame, path: pathlib.Path) -> None:
    book = Book()
    contents = [
        ('Table 1', 'Single- and multi-objective test function parameters (Table 1 of the paper).'),
        ('Table 2', 'Wins/ties/losses of each configuration against the baseline over the 15 '
                    'single-objective functions.'),
        ('Table 3', 'Single-objective functions on which a configuration significantly '
                    'outperforms the baseline under at least one budget.'),
        ('Table 4', 'Mean exploration percentage (XPL%) over a run, at equal evaluations: median '
                    'over the 15 single-objective functions, with its range.'),
        ('Table 5', 'Wins/ties/losses of the 23 configurations on the origin-centred functions '
                    'and on their shifted versions.'),
        ('Table 6', 'Wins/ties/losses of each configuration against NSGA-II over the five ZDT '
                    'problems, in IGD, hypervolume and spread.'),
        ('Table S1', 'ZDT problems on which a configuration significantly outperforms NSGA-II in '
                     'spread or hypervolume under at least one budget, with the IGD beside it.'),
        ('SO results', 'Every single-objective comparison (data/so_results.csv).'),
        ('MO results', 'Every multi-objective comparison, in IGD, HV and spread '
                       '(data/mo_results.csv).'),
        ('HV reference points', 'Median HV at the three reference points and IGD, with their '
                                'tests (data/mo_hv_reference_points.csv).'),
        ('Exploration', 'Exploration statistics per function, size and configuration '
                        '(data/so_exploration_summary.csv).')]
    book.add('Contents', 'Supplementary tables - Effects of a Dropout-Inspired Operator On '
             'Evolutionary Algorithms', [], ['Sheet', 'Contents'], contents, notes=[
                 'Rates in parentheses: r_i, r_p, r_pe. Verdicts: paired Wilcoxon signed-rank '
                 'test, Benjamini-Hochberg correction over the 23 configurations of each '
                 'problem, dimensionality, budget and metric, alpha = 0.05; win (loss) when '
                 'p (adj.) < 0.05 and A12 > 0.5 (A12 < 0.5).',
                 'Δ%: improvement of the median over the baseline, 100 (median_BL - median) / '
                 'median_BL, with the sign reversed for HV, so that positive values are '
                 'improvements. See README.md for every column.'])
    book.add('Table 1', 'Table 1. Single- and multi-objective test function parameters', [],
             ['Parameter', 'SO value', 'MO value'],
             [[a, b, c if c is not None else b] for a, b, c in SETTINGS], notes=SETTINGS_NOTES)
    wtl_note = ('Cells: wins/ties/losses (paired Wilcoxon test, Benjamini-Hochberg correction '
                'over the 23 configurations of each function, alpha = 0.05). Bold: more wins '
                'than losses.')
    book.add('Table 2', 'Table 2. Wins/ties/losses of each configuration against the baseline '
             'over the 15 single-objective functions', *table2(v), notes=[wtl_note])
    groups, header, rows = table3(v)
    book.add('Table 3', 'Table 3. Single-objective functions on which a configuration '
             'significantly outperforms the baseline under at least one budget, with the median '
             'error f(x) - f* of every such configuration under both', groups, header, rows,
             {j: f for j, f in zip(range(5, 15), [SCI, PCT, '0.00', P, None] * 2)})
    groups, header, rows = table4(summary)
    book.add('Table 4', 'Table 4. Mean exploration percentage (XPL%) over a run, at equal '
             'evaluations: median over the 15 single-objective functions, with its range',
             groups, header, rows, {j: '0.0' for j in range(2, 8)})
    book.add('Table 5', 'Table 5. Wins/ties/losses of the 23 dropout configurations against the '
             'baseline on the functions whose optimum is the origin and on the same functions '
             'with the optimum moved away from it', *table5(v), notes=[wtl_note])
    book.add('Table 6', 'Table 6. Wins/ties/losses of each configuration against NSGA-II over '
             'the five ZDT problems, in IGD, hypervolume and spread', *table6(v),
             notes=[wtl_note])
    groups, header, rows = table_s1(v)
    book.add('Table S1', 'Table S1. ZDT problems on which a configuration significantly '
             'outperforms the baseline in spread (lower is better) or hypervolume (HV), under at '
             'least one budget, with the median IGD of the baseline and of every such '
             'configuration under both', groups, header, rows,
             {j: f for j, f in zip(range(5, 15), [SCI, PCT, P, SCI, None] * 2)})
    book.data('SO results', 'Every single-objective comparison against the baseline '
              '(data/so_results.csv)', so)
    book.data('MO results', 'Every multi-objective comparison against NSGA-II '
              '(data/mo_results.csv)', mo)
    book.data('HV reference points', 'Hypervolume at the reference points r = 1 + 1/(N - 1), '
              '1.1 and 1.5, and IGD: medians and tests (data/mo_hv_reference_points.csv)', refs)
    book.data('Exploration', 'Exploration per function, size and configuration, at equal '
              'evaluations (data/so_exploration_summary.csv)', summary)
    book.save(path)

# ------------------------------------------------------------------------------ README

README = '''# Supplementary Materials

**Effects of a Dropout-Inspired Operator On Evolutionary Algorithms** - supplementary
figures and tables, and the data behind every table and figure of the paper.

All results are those of the paper: a real-coded GA (single-objective) and NSGA-II
(multi-objective) with the settings of Table 1, compared with 23 dropout configurations
on 15 single-objective functions and 5 ZDT problems, at n = 10 and n = 40 decision
variables, over 30 independent runs per configuration (seeds 42-71), under two budgets:
an equal number of function evaluations (200,200) and an equal number of generations
(1000 after the initial population).

## Contents

```
Supplementary_Materials/
|-- README.md                this file
|-- figures/
|   |-- main/                the figures of the paper (Fig. 1-7)
|   `-- supplementary/       Fig. S1-S3
|-- tables/
|   |-- Tables.xlsx          every table of the paper (Tables 1-6 and S1) and the
|   |                        complete results, one sheet each
|   `-- latex/               the LaTeX source of each table
@@TREE_DATA@@
```

## Supplementary figures

**Fig. S1** (`figures/supplementary/FigS1_trajectories_n10.pdf`). Error f(x) - f* against
the function evaluations spent, at equal evaluations, on every single-objective function
at n = 10: median (line) and interquartile range (band) over 30 runs, for the baseline GA
and for IDrop (0.25), PDrop (0.25) and PDrop (elitist). The curves of every configuration
are in `data/so_trajectories.csv`.

**Fig. S2** (`figures/supplementary/FigS2_trajectories_n40.pdf`). As Fig. S1, at n = 40.

**Fig. S3** (`figures/supplementary/FigS3_xpl_xpt_n40.pdf`). Exploration (XPL%, solid)
and exploitation (XPT% = 100 - XPL%, dashed) percentages against the function evaluations
spent, at equal evaluations, on Rastrigin (top) and Weierstrass (BBOB f16, bottom) at
n = 40, for the baseline GA, IDrop (0.25), PDrop (0.25) and PDrop (elitist): median and
interquartile range over 30 runs.

## Supplementary table

**Table S1** (`tables/latex/TableS1_wins_mo.tex`, sheet `Table S1` of `tables/Tables.xlsx`).
ZDT problems on which a configuration significantly outperforms NSGA-II in spread (lower
is better) or hypervolume (HV), under at least one budget, with the median IGD of NSGA-II
and of every such configuration under both budgets. It details the multi-objective wins
counted in Table 6, including the hypervolume wins discussed in Section 4.

## Figures and tables of the paper

| Paper | File | Data |
|---|---|---|
| Fig. 1 | `figures/main/Fig01a_IDrop.pdf`, `Fig01b_PDrop.pdf` (and `.png`) | - |
| Fig. 2 | `figures/main/Fig02_verdicts.pdf` | `so_results.csv` (`verdict`) |
| Fig. 3 | `figures/main/Fig03_trajectories.pdf` | `so_trajectories.csv` |
| Fig. 4 | `figures/main/Fig04_exploration.pdf` | `so_exploration_curves.csv` |
| Fig. 5 | `figures/main/Fig05_exploration_vs_error.pdf` | `so_exploration_summary.csv` (`added_mean_xpl`, `log10_median_error_ratio`), `so_results.csv` (`verdict`) |
| Fig. 6 | `figures/main/Fig06_fronts.pdf` | `mo_fronts.csv` (equal evaluations) |
| Fig. 7 | `figures/main/Fig07_mo_tradeoff.pdf` | `mo_results.csv` (IGD and spread) |
| Fig. S1, S2 | `figures/supplementary/` | `so_trajectories.csv` |
| Fig. S3 | `figures/supplementary/` | `so_exploration_curves.csv` |
| Table 1 | `tables/latex/Table1_settings.tex` | - |
| Table 2 | `tables/latex/Table2_wtl_single.tex` | `so_results.csv` |
| Table 3 | `tables/latex/Table3_wins_single.tex` | `so_results.csv` |
| Table 4 | `tables/latex/Table4_exploration.tex` | `so_exploration_summary.csv` (`mean_xpl`) |
| Table 5 | `tables/latex/Table5_shifted.tex` | `so_results.csv` |
| Table 6 | `tables/latex/Table6_wtl_mo.tex` | `mo_results.csv` |
| Table S1 | `tables/latex/TableS1_wins_mo.tex` | `mo_results.csv` |
| HV reference-point check (Section 3-4) | - | `mo_hv_reference_points.csv`, `mo_runs.csv` |
| Exploration on ZDT (Section 4) | - | `mo_exploration_curves.csv` |

The LaTeX tables use the packages `booktabs`, `makecell`, `threeparttable` and `graphicx`;
Table 1 cites two references of the paper.

## Conventions

**Budgets** (`budget`). `equal evaluations`: every run stops once it has spent 200,200
function evaluations, what the baseline spends in 1000 generations. `equal generations`:
every run evolves for 1000 generations after the initial population, so the evaluations it
spends depend on the configuration (Section 2.4).

**Problems** (`problem_id`, with its name in `function` or `problem`). f* is the optimal
value from which the single-objective error f(x) - f* is measured. In a shifted function
f(x - o), the shift o is drawn uniformly within 80% of each variable's range, once for all
runs; the BBOB functions are instance 1.

@@PROBLEMS@@

**Configurations** (`config_id`, with its name in the paper in `configuration`). The name
of a configuration gives its rates in percent: `i` the per-variable dropout rate r_i, `p`
the population dropout rate r_p, `e` the exemption rate r_pe; `-e` marks the elitist forms,
which run every rate they have at 0.25. On the multi-objective problems the baseline is
NSGA-II.

@@CONFIGS@@

**Statistics.**

- *Error* (single-objective): f(x) - f* of the best solution found in a run; for Schwefel
  it is measured from 0.
- *IGD* (lower is better), *HV* (higher is better) and *spread* (lower is better) are
  computed on the archive of every non-dominated solution found during a run. The HV is
  computed with the objectives normalised so that the ideal and nadir points of the true
  Pareto front are (0, 0) and (1, 1), against the reference point (r, r) with
  r = 1 + 1/(N - 1), N = 200 (r = 1 + 1/199, about 1.005); r = 1.1 and r = 1.5 are a
  sensitivity check.
- Every configuration is compared with the baseline of the same problem, size and budget
  by a Wilcoxon signed-rank test paired by seed (run i of every configuration uses seed
  42 + i). `p_adj` is the p-value adjusted by the Benjamini-Hochberg procedure over the 23
  configurations of each problem, size, budget and metric. `a12` is the Vargha-Delaney A12,
  the probability that a run of the configuration outperforms a run of the baseline, ties
  counting one half. `verdict` is `win` (`loss`) when `p_adj` < 0.05 and `a12` > 0.5
  (`a12` < 0.5), and `tie` otherwise.
- `delta_pct` is the improvement of the median over the baseline, Eq. (11):
  100 (median_BL - median) / median_BL, with the sign reversed for HV, so that positive
  values are improvements.
- *Exploration*: XPL% = 100 Div / Div_max, with Div the dimension-wise diversity of
  Eq. (9) and Div_max the largest diversity of the same run; XPT% = 100 - XPL%. The
  diversity was recorded under the equal-evaluations budget, in a second execution of
  those cells that logged it (`--log_div`).

## Data files (`data/`)

All files are comma-separated, UTF-8, with a header row; numbers carry 10 significant
digits and empty cells mean "not applicable". Columns shared by several files: `budget`,
`problem_id`, `function` or `problem`, `n` (number of decision variables), `config_id` and
`configuration`; `so_results.csv` and `mo_results.csv` also describe each configuration by
`mechanism`, `r_i`, `r_p`, `r_pe` and `elitist_form`.

@@FILES@@

**`so_results.csv`** - every single-objective comparison: one row per configuration,
function, n and budget.
- `median`, `best`, `worst`, `std`: median, best, worst and standard deviation of the
  error over the 30 runs; `baseline_median`, `baseline_best`, `baseline_worst`,
  `baseline_std`: the same for the baseline under the same budget.
- `delta_pct`, `a12`, `p_adj`, `verdict`: see Statistics.

**`mo_results.csv`** - every multi-objective comparison: one row per configuration, ZDT
problem, n, budget and metric (`IGD`, `HV` or `Spread`).
- `median`, `baseline_median`: median of the metric over the 30 runs, for the
  configuration and for NSGA-II.
- `delta_pct`, `a12`, `p_adj`, `verdict`: see Statistics; A12 is the probability of a
  better value - lower IGD and spread, higher HV.

@@RUNS@@

**`mo_hv_reference_points.csv`** - one row per configuration (NSGA-II included), ZDT
problem, n and budget: the median HV at each reference point (`hv_*`, `hv_r1.1_*`,
`hv_r1.5_*`) and the median IGD (`igd_*`), each with its `p_adj` and its verdict, decided
by `p_adj` < 0.05 and the direction of the medians (empty for NSGA-II).

**`mo_fronts.csv`** - the fronts of Fig. 6: for every configuration (NSGA-II included),
problem, n and budget, the archive of the run with the median IGD, thinned to at most 400
points spread along f1; and 100 points of the true Pareto front (`config_id` =
`reference`).
- `run`, `run_igd`: the run drawn and its IGD (empty for the true front).
- `f1`, `f2`: the two objectives.

**`so_trajectories.csv`** - the error curves of Fig. 3, S1 and S2, for every
configuration (baseline included), function, n and budget: the median and the first and
third quartiles over the 30 runs of the best error found so far, at 100 points evenly
spaced on the axis of the evaluations spent.
- `evals`: function evaluations spent. Under equal generations each configuration spends
  a different number of evaluations in its 1000 generations; Fig. 3 (right) rescales the
  axis linearly to generations.
- `error_median`, `error_q1`, `error_q3`: errors below 1e-8 are recorded as 1e-8.

**`so_exploration_curves.csv`** - the XPL% curves of Fig. 4 and S3, at equal evaluations,
for every configuration (baseline included), function and n: the median and the first and
third quartiles over the 30 runs of XPL% at 100 points of the evaluations axis.
- `evals`, `xpl_median`, `xpl_q1`, `xpl_q3` (XPT% = 100 - XPL%).

**`mo_exploration_curves.csv`** - the same on the ZDT problems, for the seven
configurations on which the diversity was recorded there: @@ZDT_XPL@@.

**`so_exploration_summary.csv`** - one row per configuration (baseline included),
function and n, at equal evaluations.
- `mean_xpl`: mean of the median XPL% curve over the run; Table 4 gives its median,
  minimum and maximum over the 15 functions.
- `mean_xpl_second_half`: the same over the second half of the run.
- `evals_to_xpl_5pct`: evaluations after which the median XPL% first falls to 5% or less
  (empty if it never does).
- `added_mean_xpl`: `mean_xpl` less that of the baseline (horizontal axis of Fig. 5).
- `log10_median_error_ratio`: log10 of the median error of the configuration over that of
  the baseline (vertical axis of Fig. 5).
- `spearman_rho`: Spearman's rank correlation between `added_mean_xpl` and
  `log10_median_error_ratio` over the 23 configurations of the function and n, repeated on
  each of its rows.

@@CLOSING@@
'''

#: The parts of the README that depend on whether the runs were exported, without and with.
TREE_DATA = ('`-- data/                    the data behind every table and figure, as CSV',
             '|-- data/                    the data behind every table and figure, as CSV\n'
             '`-- metadata/                the configuration of every cell, the problems, the\n'
             '                             software')
SO_RUNS = '''**`so_runs.csv`** - every single-objective run: one row per run of every configuration
(baseline included), function, n and budget.
- `run` (0-29) and `seed` (42 + run): runs with the same index are paired in the tests.
- `f_best`: objective value of the best solution the run found; `error`: its error
  f(x) - f*, counted as 0 below 1e-8, the value every statistic of `so_results.csv` is
  computed from.
- `evaluations`: function evaluations spent; `generations`: generations run.

'''
MO_RUNS = '''**`mo_runs.csv`** - every multi-objective run: one row per run of every
configuration (NSGA-II included), ZDT problem, n and budget.
- `run` (0-29) and `seed` (42 + run): runs with the same index are paired in the tests.
- `hv`: hypervolume against (r, r), r = 1 + 1/199; `hv_r1.1`, `hv_r1.5`: against r = 1.1
  and r = 1.5; `igd`: IGD.'''
MO_RUNS_EXPORT = '''
- `spread`: spread of the final archive; `archive_size`: the number of non-dominated
  solutions in it; `evaluations`, `generations`: as in `so_runs.csv`.'''
METADATA = '''## Metadata (`metadata/`)

- `experiment_cells.csv` - one row per cell (configuration, problem, n and budget): the
  settings of its 30 runs as the experiment code builds them (population, operators and
  their parameters, rates and estimator of the dropout mechanisms, budget), the
  command-line flags of the cell, where its runs come from (`source`: `original`, or
  `rerun` for the BBOB cells run again with the constant offset kept out of the bias
  correction, as Section 2.1 describes; `f_bias` is that offset, f* of the instance), and
  whether its runs recorded the diversity (`diversity_logged`: the exploration curves come
  from the second execution described under *Exploration*). A cell of equal evaluations
  stops when its `evaluation_budget` is spent, so it has no `ngen`; a cell of equal
  generations runs `ngen` = 1001 generations, the initial population included, and has no
  `evaluation_budget`.
- `cell_configurations.json` - the complete configuration of every cell.
- `problem_definitions/` - the definition of each problem at each size as the runs
  recorded it: bounds, number of objectives and, for the shifted functions, the shift o.
- `environment.txt` - the Python version and the version of every package the runs used.

'''
CLOSING = ('The files hold summaries over the 30 runs - their median, quartiles, best, worst '
           'and\nstandard deviation - except the multi-objective HV and IGD, which are given '
           'for every run.',
           'The final result of every run is in `so_runs.csv` and `mo_runs.csv`; the other '
           'files hold\nsummaries over the 30 runs. The logbook of every run, generation by '
           'generation, the\nfinal archive of every multi-objective run and the best '
           'solution of every\nsingle-objective run are in the dataset referred to in the '
           "paper's data availability\nstatement.")

def markdown(rows: list, header: list) -> str:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows])

def readme(counts: dict, zdt: list, exported: bool = False) -> str:
    def rate(x):
        return '' if np.isnan(x) else f'{x:.2f}'
    problems = markdown([(f'`{p}`', name, f_star or '-', 'multi' if p.startswith('zdt')
                          else 'single') for p, (name, f_star) in PROBLEMS.items()],
                        ['problem_id', 'name', 'f*', 'objectives'])
    configs = []
    for v in order(ALL_CONFIGS):
        c = configuration(v)
        configs.append((f'`{v}`', label(v), c['mechanism'], rate(c['r_i']), rate(c['r_p']),
                        rate(c['r_pe']), 'yes' if c['elitist_form'] else ''))
    configs = markdown(configs, ['config_id', 'configuration', 'mechanism', 'r_i', 'r_p',
                                 'r_pe', 'elitist form'])
    files = markdown([(f'`{name}`', f'{n:,}') for name, n in counts.items()], ['file', 'rows'])
    runs = (SO_RUNS if exported else '') + MO_RUNS + (MO_RUNS_EXPORT if exported else '')
    text = (README.replace('@@PROBLEMS@@', problems).replace('@@CONFIGS@@', configs)
            .replace('@@FILES@@', files).replace('@@ZDT_XPL@@', ', '.join(zdt))
            .replace('@@TREE_DATA@@', TREE_DATA[exported]).replace('@@RUNS@@', runs)
            .replace('@@CLOSING@@', CLOSING[exported] + ('\n\n' + METADATA if exported else '')))
    return text.rstrip() + '\n'

#: Every configuration of the paper, the baseline included.
ALL_CONFIGS = ['base', 'idrop-i25', 'idrop-i75', 'pdrop-p25', 'pdrop-p75', 'pdrop-e',
               *[f'ipdrop1-i{a}-p{b}' for a in (25, 75) for b in (25, 75)], 'ipdrop1-e',
               *[f'ipdrop2-i{a}-e{b}' for a in (25, 75) for b in (25, 75)],
               *[f'ipdrop3-i{a}-p{b}-e{c}' for a in (25, 75) for b in (25, 75)
                 for c in (25, 75)], 'ipdrop3-e']

# --------------------------------------------------------------------------------- main

def build(root: pathlib.Path, out: pathlib.Path, export=None) -> pathlib.Path:
    paper = root / 'paper'
    if export is not None:
        print(f'adding the runs exported in {export}')
    with tempfile.TemporaryDirectory() as tmp:
        base = pathlib.Path(tmp) / TOP
        for kind, files in FIGURES.items():
            (base / 'figures' / kind).mkdir(parents=True)
            for src, dst in files.items():
                shutil.copyfile(paper / src, base / 'figures' / kind / dst)
        (base / 'tables' / 'latex').mkdir(parents=True)
        for src, dst in TABLES.items():
            shutil.copyfile(paper / src, base / 'tables' / 'latex' / dst)

        v = comparisons(root)
        so, mo = so_results(v), mo_results(v)
        summary = exploration_summary(root, so)
        refs = mo_reference_points(root)
        zdt = exploration_curves(root / 'tables' / 'paper_xpl.csv', multi=True)
        runs_mo, problems = mo_runs(root, export)
        data = {'so_results.csv': so, 'mo_results.csv': mo, 'mo_runs.csv': runs_mo,
                'mo_hv_reference_points.csv': refs,
                'mo_fronts.csv': mo_fronts(root), 'so_trajectories.csv': so_trajectories(root),
                'so_exploration_curves.csv': exploration_curves(
                    root / 'tables' / 'paper_xpl_all.csv', multi=False),
                'mo_exploration_curves.csv': zdt, 'so_exploration_summary.csv': summary}
        if export is not None:
            runs_so = so_runs(export)
            problems += check_runs(runs_so, so, runs_mo, mo)
            if problems:
                raise SystemExit('the exported runs do not reproduce the tables of the paper, '
                                 'so no zip was written:\n  ' + '\n  '.join(problems[:50])
                                 + (f'\n  ... and {len(problems) - 50} more'
                                    if len(problems) > 50 else ''))
            data = {'so_results.csv': so, 'so_runs.csv': runs_so, **data}
            meta = base / 'metadata'
            meta.mkdir()
            experiment_cells(export).to_csv(meta / 'experiment_cells.csv', index=False,
                                            float_format='%.10g', lineterminator='\n')
            for name in ('cell_configurations.json', 'environment.txt'):
                shutil.copyfile(export / name, meta / name)
            shutil.copytree(export / 'problems', meta / 'problem_definitions')
        (base / 'data').mkdir()
        for name, d in data.items():
            d.to_csv(base / 'data' / name, index=False, float_format='%.10g',
                     lineterminator='\n')
        workbook(v, so, mo, refs, summary, base / 'tables' / 'Tables.xlsx')
        counts = {name: len(d) for name, d in data.items()}
        (base / 'README.md').write_text(
            readme(counts, [label(c) for c in order(zdt.config_id.unique())],
                   exported=export is not None), encoding='utf-8')

        archive = pathlib.Path(tmp) / f'{TOP}.zip'
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for f in sorted(p for p in base.rglob('*') if p.is_file()):
                z.write(f, f.relative_to(base.parent).as_posix())
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive, out)
        for name, n in counts.items():
            print(f'{n:>8,} rows  data/{name}')
    return out

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=str(HERE),
                    help='the folder holding tables/, tables-paper-standard-*/ and paper/')
    ap.add_argument('--out', default=str(HERE / 'supplementary' / f'{TOP}.zip'))
    ap.add_argument('--export', default=str(HERE / 'paper-export'),
                    help="the copy of paper_export.py's supplementary/ folder; without it the "
                         'zip has no per-run results and no metadata')
    args = ap.parse_args()
    export = export_folder(pathlib.Path(args.export))
    if export is None:
        print(f'no export in {args.export}: building without per-run results and metadata')
    out = build(pathlib.Path(args.root), pathlib.Path(args.out), export)
    print(f'{out.stat().st_size / 2 ** 20:.1f} MB -> {out}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
