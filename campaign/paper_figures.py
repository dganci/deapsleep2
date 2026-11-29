#!/usr/bin/env python3
# The tables and figures of the extension of Ganci & Correia (2026), under the
# standard GA: from the re-evaluation's verdicts (paper_verdicts.py), its
# trajectories and fronts (traces.py --paper) and its exploration (paper_xpl.py).

import argparse
import math
import pathlib
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from plots._common import colour, save_figure  # noqa: E402
from deapsleep.src.utils.acmstyle import use_acm_style  # noqa: E402

FAMILIES = {'idrop': 'IDrop', 'pdrop': 'PDrop', 'ipdrop1': r'I\&PDrop1',
            'ipdrop2': r'I\&PDrop2', 'ipdrop3': r'I\&PDrop3'}
RATE_RE = re.compile(r'(?P<k>[ipe])(?P<v>\d+)')
#: The two budgets of the standard GA, as the text names them.
COMBOS = {'standard-fes': 'Equal evaluations', 'standard-gens': 'Equal generations'}
PROBLEMS = {'ackley': 'Ackley', 'ackley_shifted': 'Ackley (shifted)', 'griewank': 'Griewank',
            'griewank_shifted': 'Griewank (shifted)', 'rastrigin': 'Rastrigin',
            'rastrigin_shifted': 'Rastrigin (shifted)', 'rosenbrock': 'Rosenbrock',
            'schwefel': 'Schwefel', **{f'bbob-f{n}-1': f'BBOB $f_{{{n}}}$'
                                       for n in (2, 10, 16, 17, 21, 23, 24)},
            **{f'zdt{n}': f'ZDT{n}' for n in (1, 2, 3, 4, 6)}}
#: f* of each single-objective function: BBOB instance 1, and the Schwefel formula's own
#: minimum, 418.9829 n less n times 420.9687 sin(sqrt(420.9687)); its errors are counted from 0.
OPTIMA = {**{p: '0' for p in ('ackley', 'ackley_shifted', 'griewank', 'griewank_shifted',
                              'rastrigin', 'rastrigin_shifted', 'rosenbrock')},
          'schwefel': r'1.27\times10^{-5}n', 'bbob-f2-1': '-209.88', 'bbob-f10-1': '-54.94',
          'bbob-f16-1': '71.35', 'bbob-f17-1': '-16.94', 'bbob-f21-1': '40.78',
          'bbob-f23-1': '6.87', 'bbob-f24-1': '102.61'}
SHIFTED = ('ackley', 'griewank', 'rastrigin')
#: The mechanisms whose trajectories the supplementary figures draw on every function.
DRAWN = ('base', 'idrop-i25', 'pdrop-p25', 'pdrop-e')
#: One colour per configuration where several of one family share a panel.
WIN_COLOURS = ('#4c4c4c', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b',
               '#e377c2', '#17becf', '#bcbd22')
FRONT_PROBLEMS = ('zdt1', 'zdt2', 'zdt3', 'zdt4', 'zdt6')
#: The configurations whose fronts are drawn: NSGA-II and one of each mechanism, at the rates
#: the text discusses.
FRONT_METHODS = ('base', 'idrop-i25', 'pdrop-p25', 'pdrop-e', 'ipdrop1-i25-p25',
                 'ipdrop2-i75-e75', 'ipdrop3-i25-p25-e75')
#: The true Pareto front of each ZDT problem, f2 as a function of f1 (Zitzler et al. 2000).
TRUE_FRONTS = {'zdt1': lambda f: 1 - np.sqrt(f), 'zdt2': lambda f: 1 - f ** 2,
               'zdt3': lambda f: 1 - np.sqrt(f) - f * np.sin(10 * np.pi * f),
               'zdt4': lambda f: 1 - np.sqrt(f), 'zdt6': lambda f: 1 - f ** 2}
#: A point on the true front, to the precision of a log axis.
GAP_FLOOR = 1e-8
#: The configurations whose XPL% and XPT% are drawn side by side, and where.
XPT_METHODS = ('base', 'idrop-i25', 'pdrop-p25', 'pdrop-e')
XPT_PROBLEMS = ('rastrigin', 'bbob-f16-1')
MO_METRICS = {'igd': 'IGD', 'hv': 'HV', 'spread': r'Spread $\Delta$'}
#: The same metrics as a row of a long table names them.
MO_SHORT = {'hv': 'HV', 'spread': r'$\Delta$'}
#: The functions and sizes picked out in the exploration-error plot: every one with a point
#: below zero beyond a hair's breadth, with its marker and colour.
HIGHLIGHTED = {('bbob-f16-1', 40): ('o', '#d62728'), ('bbob-f17-1', 40): ('^', '#d62728'),
               ('bbob-f16-1', 10): ('o', '#1f77b4'), ('bbob-f17-1', 10): ('^', '#1f77b4'),
               ('bbob-f10-1', 10): ('s', '#2ca02c')}
#: The text width of ACM's single-column acmsmall format, in inches: a figure this wide prints at its own size.
TEXT_WIDTH = 5.3
#: The width of a figure that need not fill the line, so that it takes less of the page.
FIGURE_WIDTH = 4.5
#: The generations of the equal-generations budget, after the initial population.
GENERATIONS = 1000
#: The rows of a table split across pages that one page holds.
PAGE_ROWS = 52
#: The rows the caption takes from the first of those pages.
CAPTION_ROWS = 6

def family(variant: str) -> str:
    return variant.split('-')[0]

def rates(variant: str) -> dict:
    '''The rates a variant is named by, as r_i, r_p and r_pe.'''
    return {m['k']: int(m['v']) / 100 for m in RATE_RE.finditer(variant.split('-', 1)[-1])}

def label(variant: str) -> str:
    '''A variant as the text names it: its method, its rates, and elitist where it is.'''
    if variant == 'base':
        return 'Baseline'
    if variant.endswith('-e'):
        return f'{FAMILIES[family(variant)]} (elitist)'
    r = rates(variant)
    return f'{FAMILIES[family(variant)]} (' + ', '.join(
        f'{v:.2f}' for k in 'ipe' if (v := r.get(k)) is not None) + ')'

def sci(x: float) -> str:
    '''A number for a table: plain between 0.01 and 1000, in e-notation outside.'''
    if x == 0 or not np.isfinite(x):
        return '0' if x == 0 else '--'
    if 1e-2 <= abs(x) < 1e3:
        return f'{x:.3g}'
    e = math.floor(math.log10(abs(x)))
    return rf'${x / 10 ** e:.2f}\mathrm{{e}}{{{e}}}$'

def with_optimum(problem: str) -> str:
    '''A single-objective function with its f* below it, for a table cell.'''
    return rf'\makecell[l]{{{PROBLEMS[problem]}\\($f^*={OPTIMA[problem]}$)}}'

def short(variant: str) -> str:
    '''A variant as a table row names it: its rates without the leading zero.'''
    return label(variant).replace('0.', '.').replace(', ', ',')

def pvalue(p: float) -> str:
    '''An adjusted p-value, starred at 0.05, 0.01 and 0.001.'''
    stars = '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else ''
    e = math.floor(math.log10(p))
    text = f'{p:.2f}' if e >= -1 else rf'{p / 10 ** e:.1f}\mathrm{{e}}{{{e}}}'
    return rf'${text}$' + (rf'\textsuperscript{{{stars}}}' if stars else '')

def change(r, metric: str) -> float:
    '''The improvement of the median over the baseline, in per cent, larger HV being better.'''
    ratio = r['median'] / r.base_median
    return 100 * (ratio - 1 if metric == 'hv' else 1 - ratio)

def wtl(s: pd.Series) -> str:
    w, t, l = ((s == v).sum() for v in ('win', 'tie', 'loss'))
    cell = f'{w}/{t}/{l}'
    return rf'\textbf{{{cell}}}' if w > l else cell

def combo_header(first: str, total: int) -> list:
    '''Two header rows: the budget over its sizes, each size with the total it counts out of.'''
    top = ' & '.join(rf'\multicolumn{{2}}{{c}}{{{h}}}' for h in COMBOS.values())
    return [rf'& {top} \\', r'\cmidrule(lr){2-3} \cmidrule(lr){4-5}',
            rf'{first} & ' + ' & '.join([rf'$n{{=}}10$ (/{total})',
                                          rf'$n{{=}}40$ (/{total})'] * 2) + r' \\']

def table(body: list, columns: str, caption: str, name: str, wide: bool = True,
          fit: bool = False) -> str:
    '''A booktabs table in its float; fit scales it down to the text width where it would overflow.'''
    env = 'table*' if wide else 'table'
    tabular = [rf'\begin{{tabular}}{{{columns}}}', r'\toprule', *body, r'\bottomrule',
               r'\end{tabular}']
    if fit:
        tabular = [r'\resizebox{\textwidth}{!}{%', *tabular, '}']
    size = r'\small' if wide else r'\footnotesize\setlength{\tabcolsep}{3pt}'
    return '\n'.join([rf'\begin{{{env}}}', r'\centering', size, rf'\caption{{{caption}}}',
                      rf'\label{{tab:{name}}}', *tabular, rf'\end{{{env}}}', ''])

def order(variants) -> list:
    return sorted(variants, key=lambda v: (list(FAMILIES).index(family(v)), v.endswith('-e'), v))

def wtl_table(verdicts: pd.DataFrame, metric: str, caption: str, name: str) -> str:
    '''Wins, ties and losses against the baseline of every variant, per combination and size.'''
    d = verdicts[verdicts.metric == metric]
    cells = d.groupby(['variant', 'combo', 'dim']).verdict.apply(wtl)
    body = combo_header('Configuration', d.problem.nunique()) + [r'\midrule']
    for v in order(d.variant.unique()):
        body.append(label(v) + ' & ' + ' & '.join(cells[(v, c, n)] for c in COMBOS
                                                  for n in (10, 40)) + r' \\')
    return table(body, 'lcccc', caption, name, wide=False)

def wtl_mo_table(verdicts: pd.DataFrame, caption: str) -> str:
    '''Wins, ties and losses on ZDT in IGD, hypervolume and spread, in one table.'''
    d = verdicts[verdicts.metric.isin(list(MO_METRICS))]
    cells = d.groupby(['variant', 'metric', 'combo', 'dim']).verdict.apply(wtl)
    head = ' & '.join(rf'\multicolumn{{4}}{{c}}{{{t}}}' for t in MO_METRICS.values())
    budgets = ' & '.join([rf'\multicolumn{{2}}{{c}}{{{h.split()[1]}}}' for h in COMBOS.values()]
                         * len(MO_METRICS))
    body = [rf'& {head} \\', ' '.join(rf'\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}'
                                      for i in range(len(MO_METRICS))),
            rf'& {budgets} \\',
            r'Configuration & ' + ' & '.join(['$n{=}10$', '$n{=}40$'] * 2 * len(MO_METRICS))
            + r' \\', r'\midrule']
    for v in order(d.variant.unique()):
        body.append(label(v) + ' & ' + ' & '.join(
            cells[(v, m, c, n)] for m in MO_METRICS for c in COMBOS for n in (10, 40)) + r' \\')
    return table(body, 'l' + 'c' * 4 * len(MO_METRICS), caption, 'wtl-mo', fit=True).replace(
        r'\small', r'\scriptsize\setlength{\tabcolsep}{2pt}', 1)

def shifted_table(verdicts: pd.DataFrame) -> str:
    '''The variants' wins, ties and losses on the origin-centred functions and on them shifted.'''
    d = verdicts[verdicts.metric == 'error']
    cells = d.groupby(['problem', 'combo', 'dim']).verdict.apply(wtl)
    body = combo_header('Function', d.variant.nunique()) + [r'\midrule']
    for p in SHIFTED:
        for name in (p, f'{p}_shifted'):
            body.append(PROBLEMS[name] + ' & ' + ' & '.join(
                cells[(name, c, n)] for c in COMBOS for n in (10, 40)) + r' \\')
    return table(body, 'lcccc', 'Wins/ties/losses of the 23 dropout configurations against '
                 'the baseline on the functions whose optimum is the origin and on the same '
                 'functions with the optimum moved away from it.', 'shifted', wide=False)

def win_sections(verdicts: pd.DataFrame, metrics) -> list:
    '''Each problem, size and metric with a win, and the configurations winning there under either budget.'''
    d = verdicts[verdicts.metric.isin(metrics)]
    w = d[d.verdict == 'win']
    keys = sorted({(p, n, m) for p, n, m in zip(w.problem, w.dim, w.metric)},
                  key=lambda k: (list(PROBLEMS).index(k[0]), k[1], list(metrics).index(k[2])))
    return [(k, order(set(w[(w.problem == k[0]) & (w.dim == k[1]) & (w.metric == k[2])].variant)))
            for k in keys]

def budget_cells(d: pd.DataFrame, key, variant: str, igd: pd.Series = None) -> list:
    '''One row's cells under each budget, in the order of COMBOS: median, change, A12, p and, on ZDT, IGD.'''
    out = []
    for combo in COMBOS:
        r = d.loc[(combo, *key, variant)]
        out += [sci(r['median']), f'{change(r, key[2]):.1f}']
        out += ([f'{r.a12:.2f}', pvalue(r.p)] if igd is None
                else [pvalue(r.p), sci(igd[(combo, key[0], key[1], variant)])])
    return out

def budget_head(columns: list, lead: int) -> list:
    '''The two header rows of a table with one block of columns per budget.'''
    k = len(columns)
    top = ' & '.join(rf'\multicolumn{{{k}}}{{c}}{{{h}}}' for h in COMBOS.values())
    rules = ' '.join(rf'\cmidrule(lr){{{lead + 1 + k * i}-{lead + k * (i + 1)}}}'
                     for i in range(len(COMBOS)))
    return [('& ' * lead) + top + r' \\', rules]

#: The caption's key to the columns, the A12 entry dropped where a table leaves it out.
A12 = r'$A_{12}$: probability that a run of the configuration outperforms one of the baseline; '
STATS = (r'Rates in parentheses: $r_i$, $r_p$, $r_{pe}$. $\Delta\%$: improvement of the median '
         'over the baseline; ' + A12 + r'$p$: paired Wilcoxon test, Benjamini-Hochberg correction '
         r'over the 23 configurations ($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$).')

def wins_single_table(verdicts: pd.DataFrame) -> str:
    '''Every single-objective win, the two budgets side by side, a row per configuration.'''
    d = verdicts.set_index(['combo', 'problem', 'dim', 'metric', 'variant']).sort_index()
    cols = ['Median', r'$\Delta\%$', '$A_{12}$', '$p$']
    body = budget_head(cols, 3) + [
        'Function & $n$ & Configuration & ' + ' & '.join(cols * len(COMBOS)) + r' \\', r'\midrule']
    for i, (key, variants) in enumerate(win_sections(verdicts, ['error'])):
        if i:
            body.append(r'\addlinespace')
        base = d.xs(key, level=['problem', 'dim', 'metric']).groupby(level='combo').base_median.first()
        body.append(f'{with_optimum(key[0])} & {key[1]} & Baseline & '
                    + ' & '.join(f'{sci(base[c])} & & &' for c in COMBOS) + r' \\')
        for v in variants:
            body.append(f' & & {short(v)} & ' + ' & '.join(budget_cells(d, key, v)) + r' \\')
    return table(body, 'lcl' + 'rrrr' * len(COMBOS),
                 'Single-objective functions on which a configuration significantly outperforms the '
                 'baseline under at least one budget, with the median error $f(x)-f^*$ of every '
                 'such configuration under both; $f^*$, the optimum, is given under each '
                 'function. ' + STATS, 'wins', fit=True).replace(
        r'\small', r'\scriptsize\setlength{\tabcolsep}{2.5pt}', 1)

def wins_multi_table(verdicts: pd.DataFrame) -> str:
    '''Every ZDT win in spread or hypervolume, both budgets side by side, with the IGD beside it, over as many pages as it takes.'''
    d = verdicts.set_index(['combo', 'problem', 'dim', 'metric', 'variant']).sort_index()
    igd = verdicts[verdicts.metric == 'igd'].set_index(['combo', 'problem', 'dim', 'variant'])['median']
    base_igd = (verdicts[verdicts.metric == 'igd'].drop_duplicates(['combo', 'problem', 'dim'])
                .set_index(['combo', 'problem', 'dim']).base_median)
    cols = ['Median', r'$\Delta\%$', '$p$', 'IGD']
    head = budget_head(cols, 3) + [
        'Problem, $n$ & Metric & Configuration & ' + ' & '.join(cols * len(COMBOS)) + r' \\',
        r'\midrule']
    sections = []
    for key, variants in win_sections(verdicts, ['spread', 'hv']):
        cells = []
        for combo in COMBOS:
            r = d.loc[(combo, *key)].iloc[0]
            cells += [sci(r.base_median), '', '', sci(base_igd[(combo, key[0], key[1])])]
        sections.append([f'{PROBLEMS[key[0]]}, {key[1]} & {MO_SHORT[key[2]]} & Baseline & '
                         + ' & '.join(cells) + r' \\'] + [
            f' & & {short(v)} & ' + ' & '.join(budget_cells(d, key, v, igd)) + r' \\'
            for v in variants])
    caption = ('ZDT problems on which a configuration significantly outperforms the baseline in '
               'spread $\\Delta$ (lower is better) or hypervolume (HV), under at least one budget, '
               'with the median IGD of the baseline and of every such configuration under both. '
               + STATS.replace(A12, ''))
    floats = []
    for i, page in enumerate(pages(sections, PAGE_ROWS, PAGE_ROWS - CAPTION_ROWS)):
        title = ([rf'\caption{{{caption}}}', r'\label{tab:wins-mo}'] if i == 0
                 else [r'{\small Table~\ref{tab:wins-mo}, continued}\par\smallskip'])
        rows = [row for j, s in enumerate(page)
                for row in ([r'\addlinespace[2pt]'] if j else []) + s]
        floats.append('\n'.join([
            r'\begin{table*}[tp]', r'\centering', *title,
            r'{\footnotesize\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{0.88}'
            r'\setlength{\aboverulesep}{1pt}\setlength{\belowrulesep}{1pt}',
            rf'\begin{{tabular}}{{@{{}}lll{"rrrr" * len(COMBOS)}@{{}}}}', r'\toprule', *head,
            *rows, r'\bottomrule', r'\end{tabular}}', r'\end{table*}']))
    return '\n'.join(floats) + '\n'

def pages(sections: list, size: int, first: int = None) -> list:
    '''Sections laid out in order on pages of at most size rows, the first of first; a section broken across two pages resumes under its label, and never leaves its first row alone.'''
    out = [[]]
    for s in sections:
        label = ' & '.join(s[0].split(' & ')[:2])
        part = []
        for row in s:
            room = first if first is not None and len(out) == 1 else size
            if sum(map(len, out[-1])) + len(part) >= room:
                carried = part if len(part) == 1 else []
                if part and not carried:
                    out[-1].append(part)
                out.append([])
                part = carried
                if not carried:
                    row = f'{label} {row[3:]}' if row.startswith(' & & ') else row
            part.append(row)
        out[-1].append(part)
    return out

def exploration_table(stats: pd.DataFrame) -> str:
    '''The mean XPL% over a run, its median over the single-objective functions, per size.'''
    mean = stats[~stats.problem.str.startswith('zdt')].groupby(['variant', 'dim']).mean_xpl
    med, lo, hi = mean.median(), mean.min(), mean.max()
    body = [r'Configuration & $n{=}10$ & $n{=}40$ \\', r'\midrule']
    for v in ['base', *order(set(stats.variant) - {'base'})]:
        body.append(label(v) + ' & ' + ' & '.join(
            f'{med[(v, n)]:.1f} [{lo[(v, n)]:.1f}, {hi[(v, n)]:.1f}]' for n in (10, 40)) + r' \\')
    return table(body, 'lcc', 'Mean exploration percentage (XPL\\%) over a run, at equal '
                 'evaluations: median over the 15 single-objective functions, with its range. '
                 'Rates in parentheses: $r_i$, $r_p$, $r_{pe}$.', 'exploration', wide=False)

def trajectories(traces: pd.DataFrame, panels: list, ncols: int, size: tuple,
                 out: pathlib.Path, fmt: str, name: str) -> pathlib.Path:
    '''Error against evaluations at equal evaluations, a panel per function and size.'''
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False, sharex=True,
                             layout='constrained')
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, (p, n) in zip(axes.flat, panels):
        t = traces[(traces.problem == p) & (traces.dim == n)]
        for m in DRAWN:
            g = t[t.method == m]
            ax.fill_between(g.evals / 1e5, g.q1, g.q3, color=colour(m), alpha=0.15, lw=0)
            ax.plot(g.evals / 1e5, g['median'], color=colour(m), lw=1.0, label=label(m))
        ax.set_yscale('log')
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which='both', labelsize=6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(rf'{PROBLEMS[p]}, $n={n}$' + '\n' + rf'($f^*={OPTIMA[p]}$)', fontsize=7)
    fig.supxlabel(r'function evaluations ($\times 10^5$)', fontsize=8)
    fig.supylabel(r'error $f(\mathbf{x}) - f^*$', fontsize=8)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='outside upper center', ncols=4, fontsize=6, frameon=False)
    return save_figure(fig, out, name, fmt)

def winning_panels(verdicts: pd.DataFrame) -> tuple:
    '''Each function and size where a configuration wins under either budget, with its winners, and a colour per configuration.'''
    panels = [(k[0], k[1], v) for k, v in win_sections(verdicts, ['error'])]
    winners = order({v for *_, vs in panels for v in vs})
    return panels, dict(zip(['base', *winners], WIN_COLOURS))

#: The columns of a trace and of an XPL% curve: who, median, first and third quartile.
TRACE = ('method', 'median', 'q1', 'q3')
XPL = ('variant', 'xpl', 'xpl_q1', 'xpl_q3')

def curves(ax, t: pd.DataFrame, methods: list, style: dict, cols: tuple,
           x=lambda g: g.evals / 1e5) -> None:
    '''The median and interquartile band of each method against x, by default the evaluations spent.'''
    who, mid, lo, hi = cols
    for m in methods:
        g = t[t[who] == m]
        ax.fill_between(x(g), g[lo], g[hi], color=style[m], alpha=0.12, lw=0)
        ax.plot(x(g), g[mid], color=style[m], lw=1.0)
    ax.tick_params(which='both', labelsize=6)
    ax.spines[['top', 'right']].set_visible(False)

def key(fig, style: dict, **where) -> None:
    '''A legend of the configurations drawn.'''
    fig.legend([plt.Line2D([], [], color=c, lw=1.5) for c in style.values()],
               [label(m) for m in style], fontsize=6, frameon=False, **where)

def generation(g: pd.DataFrame) -> pd.Series:
    '''A run's evaluations as generations: every generation of a configuration costs, on average, the same.'''
    e = g.evals
    return GENERATIONS * (e - e.iloc[0]) / (e.iloc[-1] - e.iloc[0])

def winning_trajectories(traces: dict, verdicts: pd.DataFrame, out: pathlib.Path,
                         fmt: str) -> pathlib.Path:
    '''Error wherever a configuration wins: a row per function and size, a column per budget, each against its own unit.'''
    panels, style = winning_panels(verdicts)
    axis = {'standard-fes': (lambda g: g.evals / 1e5, r'function evaluations ($\times 10^5$)'),
            'standard-gens': (generation, 'generations')}
    fig, axes = plt.subplots(len(panels), len(COMBOS), figsize=(FIGURE_WIDTH, 1.1 * len(panels) + 0.7),
                             squeeze=False, sharex='col', layout='constrained')
    for i, (p, n, vs) in enumerate(panels):
        for j, (combo, head) in enumerate(COMBOS.items()):
            ax, t = axes[i, j], traces[combo]
            curves(ax, t[(t.problem == p) & (t.dim == n)], ['base', *vs], style, TRACE,
                   axis[combo][0])
            ax.set_yscale('log')
            ax.yaxis.set_minor_formatter(NullFormatter())
            if i == 0:
                ax.set_title(head, fontsize=8)
            if i == len(panels) - 1:
                ax.set_xlabel(axis[combo][1], fontsize=7)
            if j == 0:
                ax.set_ylabel(rf'{PROBLEMS[p]}, $n={n}$' + '\n' + rf'($f^*={OPTIMA[p]}$)',
                              fontsize=7)
    key(fig, style, loc='outside upper center', ncols=3)
    fig.supylabel(r'error $f(\mathbf{x}) - f^*$', fontsize=8)
    return save_figure(fig, out, 'paper_trajectories', fmt)

def winning_exploration(xpl: pd.DataFrame, verdicts: pd.DataFrame, out: pathlib.Path,
                        fmt: str) -> pathlib.Path:
    '''XPL% against evaluations at equal evaluations, on the panels of the trajectories.'''
    panels, style = winning_panels(verdicts)
    ncols = 3
    fig, axes = plt.subplots(-(-(len(panels) + 1) // ncols), ncols, figsize=(FIGURE_WIDTH, 3.3),
                             squeeze=False, sharey=True, layout='constrained')
    for ax, (p, n, vs) in zip(axes.flat, panels):
        curves(ax, xpl[(xpl.problem == p) & (xpl.dim == n)], ['base', *vs], style, XPL)
        ax.set_title(rf'{PROBLEMS[p]}, $n={n}$', fontsize=7)
    for ax in axes.flat[len(panels):]:
        ax.set_axis_off()
    key(axes.flat[len(panels)], style, loc='center')
    fig.supxlabel(r'function evaluations ($\times 10^5$)', fontsize=8)
    fig.supylabel(r'XPL\%', fontsize=8)
    return save_figure(fig, out, 'paper_exploration', fmt)

def exploration_exploitation(table: pd.DataFrame, out: pathlib.Path, fmt: str) -> pathlib.Path:
    '''XPL% and XPT% against evaluations at D = 40, a panel per function and configuration.'''
    fig, axes = plt.subplots(len(XPT_PROBLEMS), len(XPT_METHODS), figsize=(TEXT_WIDTH, 3.0),
                             squeeze=False, sharex=True, sharey=True, layout='constrained')
    t = table[table.dim == 40]
    for i, p in enumerate(XPT_PROBLEMS):
        for j, m in enumerate(XPT_METHODS):
            ax, g = axes[i, j], t[(t.problem == p) & (t.variant == m)]
            e = g.evals / 1e5
            ax.fill_between(e, g.xpl_q1, g.xpl_q3, color=colour('base'), alpha=0.2, lw=0)
            ax.plot(e, g.xpl, color=colour('base'), lw=1.0, label=r'XPL\%')
            ax.fill_between(e, 100 - g.xpl_q3, 100 - g.xpl_q1, color=colour('pdrop'), alpha=0.2,
                            lw=0)
            ax.plot(e, 100 - g.xpl, color=colour('pdrop'), lw=1.0, ls='--', label=r'XPT\%')
            ax.tick_params(labelsize=6)
            ax.spines[['top', 'right']].set_visible(False)
            if i == 0:
                ax.set_title(label(m), fontsize=7)
            if j == 0:
                ax.set_ylabel(PROBLEMS[p], fontsize=8)
    fig.supxlabel(r'function evaluations ($\times 10^5$)', fontsize=8)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='outside upper center', ncols=2, fontsize=6, frameon=False)
    return save_figure(fig, out, 'paper_xpl_xpt', fmt)

def fronts(tables: pd.DataFrame, out: pathlib.Path, fmt: str) -> pathlib.Path:
    '''How far above the true front each point of the median-IGD front lies, at equal evaluations: a row per size, a column per problem.'''
    fig, axes = plt.subplots(2, len(FRONT_PROBLEMS), figsize=(FIGURE_WIDTH, 2.9), squeeze=False,
                             sharex='col', layout='constrained')
    for i, n in enumerate((10, 40)):
        t = tables[tables.dim == n]
        for j, p in enumerate(FRONT_PROBLEMS):
            ax, g = axes[i, j], t[t.problem == p]
            for m in reversed(FRONT_METHODS):
                h = g[g.method == m]
                gap = np.maximum(h.f2 - TRUE_FRONTS[p](h.f1), GAP_FLOOR)
                ax.plot(h.f1, gap, '.', color=colour(m), ms=1.6, rasterized=True)
            ax.set_yscale('log')
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(which='both', labelsize=5.5)
            ax.spines[['top', 'right']].set_visible(False)
            if i == 0:
                ax.set_title(PROBLEMS[p], fontsize=8)
            if i == 1:
                ax.set_xlabel('$f_1$', fontsize=7)
            if j == 0:
                ax.set_ylabel(f'$n = {n}$', fontsize=8)
    fig.supylabel(r'$f_2 - f_2^*(f_1)$', fontsize=8)
    key(fig, {m: colour(m) for m in FRONT_METHODS}, loc='outside lower center', ncols=4)
    return save_figure(fig, out, 'paper_fronts', fmt)

def mo_tradeoff(verdicts: pd.DataFrame, out: pathlib.Path, fmt: str) -> pathlib.Path:
    '''Every configuration's IGD and spread against NSGA-II's, on every ZDT problem and size, under each budget.'''
    d = verdicts[verdicts.metric.isin(['igd', 'spread'])].assign(
        ratio=lambda x: np.log10(x['median'] / x.base_median))
    won = d[(d.metric == 'spread')].set_index(['combo', 'problem', 'dim', 'variant']).verdict == 'win'
    d = d.pivot_table(index=['combo', 'problem', 'dim', 'variant'], columns='metric',
                      values='ratio')
    d['won'] = won.reindex(d.index).fillna(False).to_numpy()
    d = d.reset_index()
    fig, axes = plt.subplots(1, len(COMBOS), figsize=(FIGURE_WIDTH, 2.2), squeeze=False,
                             sharey=True, layout='constrained')
    for ax, (combo, head) in zip(axes[0], COMBOS.items()):
        ax.axhline(0, color='0.4', lw=0.6)
        ax.axvline(0, color='0.4', lw=0.6)
        g = d[d.combo == combo]
        ax.scatter(g.igd[~g.won], g.spread[~g.won], s=6, color='0.8', zorder=2)
        for fam in FAMILIES:
            for elitist in (False, True):
                h = g[g.won & (g.variant.map(family) == fam) & (g.variant.str.endswith('-e') == elitist)]
                c = colour(fam)
                ax.scatter(h.igd, h.spread, s=7, marker='o', facecolors='none' if elitist else c,
                           edgecolors=c, linewidths=0.6)
        ax.scatter([0], [0], s=40, marker='*', color='black', zorder=4)
        ax.set_title(head, fontsize=8)
        ax.set_xlabel(r'$\log_{10}$(IGD / IGD of NSGA-II)', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_ylabel(r'$\log_{10}$($\Delta$ / $\Delta$ of NSGA-II)', fontsize=7)
    fig.legend([plt.Line2D([], [], ls='', marker='*', ms=6, color='black')]
               + [plt.Line2D([], [], ls='', marker='o', ms=4, color=colour(f)) for f in FAMILIES]
               + [plt.Line2D([], [], ls='', marker='o', ms=3, color='0.8')],
               ['NSGA-II', *FAMILIES.values(), 'no spread win'], loc='outside lower center',
               ncols=7, fontsize=6, frameon=False, handletextpad=0.2, columnspacing=0.8)
    return save_figure(fig, out, 'paper_mo_tradeoff', fmt)

def verdict_map(verdicts: pd.DataFrame, out: pathlib.Path, fmt: str) -> pathlib.Path:
    '''Every single-objective verdict: a row per configuration, a column per function and size.'''
    d = verdicts[verdicts.metric == 'error']
    rows = order(d.variant.unique())
    cols = [(p, n) for p in PROBLEMS if p in set(d.problem) for n in (10, 40)]
    code = {'loss': 0, 'tie': 1, 'win': 2}
    cmap = ListedColormap([colour('pdrop'), '#e6e6e6', colour('idrop')])
    fig, axes = plt.subplots(len(COMBOS), 1, figsize=(TEXT_WIDTH, 4.8), squeeze=False,
                             layout='constrained')
    for ax, (combo, head) in zip(axes[:, 0], COMBOS.items()):
        v = d[d.combo == combo].set_index(['variant', 'problem', 'dim']).verdict
        grid = np.array([[code[v[(r, p, n)]] for p, n in cols] for r in rows])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, aspect='auto')
        ax.set_yticks(range(len(rows)), [label(r) for r in rows], fontsize=5)
        ax.set_xticks(range(len(cols)), [f'{PROBLEMS[p]} ({n})' for p, n in cols],
                      rotation=90, fontsize=5)
        ax.set_xticks(np.arange(-0.5, len(cols), 2), minor=True)
        ax.grid(which='minor', axis='x', color='white', lw=1.2)
        ax.tick_params(which='minor', length=0)
        ax.set_title(head, fontsize=8)
    handles = [Patch(color=cmap(i), label=k) for k, i in code.items()]
    fig.legend(handles=handles, loc='outside upper center', ncols=3, fontsize=6, frameon=False)
    return save_figure(fig, out, 'paper_verdicts', fmt)

def with_reruns(table: pd.DataFrame, rerun: pathlib.Path, key: list) -> pd.DataFrame:
    '''The curves of a table, a cell run again taking the place of the original where both are there.'''
    if not rerun.exists():
        return table
    new = pd.read_csv(rerun).merge(table[key].drop_duplicates(), on=key)
    kept = table.merge(new[key].drop_duplicates(), on=key, how='left', indicator=True)
    return pd.concat([kept[kept._merge == 'left_only'].drop(columns='_merge'), new],
                     ignore_index=True)

def exploration_stats(xpl: pd.DataFrame) -> pd.DataFrame:
    '''Per problem, size and variant: the mean XPL% over the run and over its second half, and the evaluations until it first falls to 5%.'''
    def one(g):
        e, x = g.evals.to_numpy(), g.xpl.to_numpy()
        half = (e - e[0]) >= (e[-1] - e[0]) / 2
        below = np.nonzero(x <= 5)[0]
        return pd.Series({'mean_xpl': x.mean(), 'late_xpl': x[half].mean(),
                          'evals_to_5': e[below[0]] if below.size else np.nan})
    return xpl.groupby(['problem', 'dim', 'variant'])[['evals', 'xpl']].apply(one).reset_index()

def added_exploration(verdicts: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    '''Each configuration's mean XPL% less the GA's, beside the log ratio of their median errors.'''
    base = stats[stats.variant == 'base'].set_index(['problem', 'dim']).mean_xpl
    d = verdicts[(verdicts.metric == 'error') & (verdicts.combo == 'standard-fes')].merge(
        stats, on=['problem', 'dim', 'variant'])
    d['dxpl'] = d.mean_xpl - [base[k] for k in zip(d.problem, d.dim)]
    d['ratio'] = np.log10(d['median'] / d.base_median)
    return d

def exploration_vs_error(d: pd.DataFrame, out: pathlib.Path, fmt: str) -> pathlib.Path:
    '''Exploration added to the GA against the median error, per configuration, function and size.'''
    fig, ax = plt.subplots(figsize=(3.4, 2.6), layout='constrained')
    ax.axhline(0, color='0.4', lw=0.6)
    marked = pd.Series(False, index=d.index)
    handles = []
    for (p, n), (marker, c) in HIGHLIGHTED.items():
        here = (d.problem == p) & (d.dim == n)
        marked |= here
        for won, face in ((True, c), (False, 'none')):
            g = d[here & ((d.verdict == 'win') == won)]
            ax.scatter(g.dxpl, g.ratio, s=13, marker=marker, facecolors=face, edgecolors=c,
                       linewidths=0.8, zorder=3)
        handles.append(plt.Line2D([], [], ls='', marker=marker, color=c, ms=4,
                                  label=rf'{PROBLEMS[p].split()[-1]}, {n}'))
    ax.scatter(d.dxpl[~marked], d.ratio[~marked], s=5, color='0.7', zorder=2)
    handles.append(plt.Line2D([], [], ls='', marker='o', color='0.7', ms=3, label='others'))
    ax.set_xlabel(r'mean XPL\% of the configuration $-$ that of the GA', fontsize=8)
    ax.set_ylabel(r'$\log_{10}$(median error / GA median error)', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(handles=handles, fontsize=5.5, frameon=False, ncols=2, handletextpad=0.2,
              columnspacing=0.8, labelspacing=0.3, borderaxespad=0.2, loc='upper right')
    return save_figure(fig, out, 'paper_exploration_vs_error', fmt)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', default=str(HERE),
                    help='the folder holding tables-paper-<config>-<protocol> and tables/')
    ap.add_argument('--out', default=str(HERE / 'paper'))
    ap.add_argument('--format', default='pdf', choices=['pdf', 'svg', 'png'])
    args = ap.parse_args()
    root, out = pathlib.Path(args.tables), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    use_acm_style()

    verdicts = pd.read_csv(root / 'tables' / 'paper_verdicts.csv')
    verdicts = verdicts[verdicts.combo.isin(COMBOS)]
    note = ('(paired Wilcoxon test, Benjamini-Hochberg correction over the 23 configurations '
            r'of each function, $\alpha = 0.05$). Rates in parentheses: $r_i$, $r_p$, $r_{pe}$. '
            'Bold: more wins than losses.')
    tex = {
        'wtl_single': wtl_table(verdicts, 'error', 'Wins/ties/losses of each configuration '
                                'against the baseline over the 15 single-objective functions '
                                + note, 'wtl-single'),
        'wtl_mo': wtl_mo_table(verdicts, 'Wins/ties/losses of each configuration against '
                               'NSGA-II over the five ZDT problems, in IGD, hypervolume and spread '
                               + note),
        'shifted': shifted_table(verdicts),
        'wins': wins_single_table(verdicts),
        'wins_mo': wins_multi_table(verdicts),
    }
    xpl = root / 'tables' / 'paper_xpl_all.csv'
    xpl = pd.read_csv(xpl) if xpl.exists() else None
    if xpl is not None:
        stats = exploration_stats(xpl)
        added = added_exploration(verdicts, stats)
        rho = added.groupby(['problem', 'dim'])[['dxpl', 'ratio']].apply(
            lambda g: spearmanr(g.dxpl, g.ratio).statistic).rename('rho').reset_index()
        stats.merge(rho, on=['problem', 'dim'], how='left').to_csv(
            root / 'tables' / 'paper_exploration_stats.csv', index=False)
        tex['exploration'] = exploration_table(stats)
    for name, text in tex.items():
        (out / f'{name}.tex').write_text(text, encoding='utf-8')
    fes = 'tables-paper-standard-fes'
    traces = {c: with_reruns(pd.read_csv(root / f'tables-paper-{c}' / 'traces.csv'),
                             root / f'tables-paper-{c}' / 'traces_fbias.csv',
                             ['problem', 'dim', 'method']) for c in COMBOS}
    single = [p for p in PROBLEMS if p in OPTIMA]
    made = [winning_trajectories(traces, verdicts, out, args.format),
            *(trajectories(traces['standard-fes'], [(p, n) for p in single], 5, (TEXT_WIDTH, 5.0),
                           out, args.format,
                           f'paper_trajectories_D{n}') for n in (10, 40)),
            fronts(pd.read_csv(root / fes / 'fronts.csv'), out, args.format),
            mo_tradeoff(verdicts, out, args.format),
            verdict_map(verdicts, out, args.format)]
    if xpl is not None:
        made += [winning_exploration(xpl, verdicts, out, args.format),
                 exploration_exploitation(xpl, out, args.format),
                 exploration_vs_error(added, out, args.format)]
    print(f'{len(tex)} tables and {len(made)} figures -> {out}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
