import pathlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ._common import COLOURS, colour, escape, save_figure

def _order(methods) -> list:
    '''The methods in the order the colours are declared, the baseline first, the rest by name.'''
    return sorted(methods, key=lambda m: (list(COLOURS).index(m) if m in COLOURS
                                          else len(COLOURS), m))

def _panel(problem, func) -> str:
    '''A CEC2017 panel is named by its function, any other by its problem.'''
    return problem if func == '' else f'F{int(func)}'

def _legend(fig, methods, **kwargs) -> None:
    handles = [Line2D([], [], color=colour(m), lw=2.5) for m in methods]
    fig.legend(handles, [escape(m) for m in methods], loc='outside upper center',
               ncols=len(methods), frameon=False, **kwargs)

def trajectories(traces: pd.DataFrame, out: pathlib.Path, fmt: str, ncols: int = 6,
                 save=save_figure):
    '''Error against evaluations, one panel per function, one figure per host and dimension.'''
    made = []
    if traces.empty:
        return made
    # a problem with no function number reads back as NaN, and NaN is not NaN
    traces = traces.assign(func=traces['func'].astype(object).where(traces['func'].notna(), ''))
    for (host, dim), group in traces.groupby(['host', 'dim']):
        panels = sorted({(p, f) for p, f in zip(group['problem'], group['func'])},
                        key=lambda pf: (pf[0], -1 if pf[1] == '' else pf[1]))
        methods = _order(group['method'].unique())
        cols = min(ncols, len(panels))
        nrows = -(-len(panels) // cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(max(2.5 * cols, 7.5), 2.0 * nrows + 1.4),
                                 squeeze=False)
        for ax in axes.flat[len(panels):]:
            ax.set_visible(False)
        for ax, (prob, f) in zip(axes.flat, panels):
            here = group[(group['problem'] == prob) & (group['func'] == f)]
            for method in methods:
                g = here[here['method'] == method]
                if g.empty:
                    continue
                c = colour(method)
                ax.fill_between(g['evals'], g['q1'], g['q3'], color=c, alpha=0.15, lw=0)
                ax.plot(g['evals'], g['median'], color=c, lw=1.8)
            ax.set_yscale('log')
            ax.set_title(escape(_panel(prob, f)), fontsize=16, pad=3)
            ax.tick_params(labelsize=13)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.xaxis.get_offset_text().set_fontsize(13)
            ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
            ax.spines[['top', 'right']].set_visible(False)
        fig.supxlabel('function evaluations', fontsize=20)
        fig.supylabel('error $f(x) - f^*$', fontsize=20)
        _legend(fig, methods, fontsize=16, title_fontsize=20,
                title=escape(f'{host}, D = {int(dim)}: median and interquartile range over runs'))
        made.append(save(fig, out, f'trajectories_{host}_D{int(dim)}', fmt))
    return made

def fronts(table: pd.DataFrame, out: pathlib.Path, fmt: str, ncols: int = 3,
           save=save_figure):
    '''The median-IGD front of each method beside the reference and the baseline, per problem.'''
    made = []
    if table.empty:
        return made
    methods = _order(m for m in table['method'].unique() if m != 'reference')
    by = ['problem', 'dim'] if 'dim' in table else ['problem']
    for key, group in table.groupby(by, dropna=False):
        prob = key[0]
        size = '' if len(key) < 2 or pd.isna(key[1]) or key[1] == '' else f'_D{int(key[1])}'
        objs = [c for c in ('f1', 'f2', 'f3') if group[c].notna().any()]
        ref = group[group['method'] == 'reference'][objs].to_numpy(float)
        runs = dict(tuple(group.groupby('method')))
        found = {m: g[objs].to_numpy(float) for m, g in runs.items()}
        three = len(objs) == 3
        nrows = -(-len(methods) // ncols)
        fig = plt.figure(figsize=(3.6 * ncols, 3.3 * nrows + 1.0))
        for k, method in enumerate(methods):
            ax = fig.add_subplot(nrows, ncols, k + 1, **({'projection': '3d'} if three else {}))
            if method != 'base' and 'base' in found and not three:
                ax.scatter(*found['base'].T, s=6, color=colour('base'), alpha=0.3, lw=0,
                           zorder=1)
            if method in found:
                ax.scatter(*found[method].T, s=10, color=colour(method), lw=0, zorder=2)
                title = f"{method}   IGD = {float(runs[method]['igd'].iloc[0]):.3g}"
            else:
                title = f'{method}: no feasible run'
            if len(ref):
                ax.scatter(*ref.T, s=2, color='k', lw=0, zorder=3)
            ax.set_title(escape(title), fontsize=17, pad=3)
            ax.tick_params(labelsize=13)
            ax.set_xlabel('$f_1$', fontsize=16)
            ax.set_ylabel('$f_2$', fontsize=16)
            if three:
                ax.set_zlabel('$f_3$', fontsize=16)
                ax.view_init(elev=25, azim=45)
            else:
                ax.spines[['top', 'right']].set_visible(False)
        handles = [Line2D([], [], ls='', marker='.', color='k', label='reference front'),
                   Line2D([], [], ls='', marker='o', color='#777777',
                          label="the panel's method")]
        if not three:
            handles.append(Line2D([], [], ls='', marker='o', color=colour('base'), alpha=0.3,
                                  label='base, for comparison'))
        fig.legend(handles=handles, loc='outside upper center', ncols=3, frameon=False,
                   fontsize=16, title_fontsize=20,
                   title=escape(f'{prob}{size}: median-IGD run of each method'))
        made.append(save(fig, out, f'fronts_{prob}{size}', fmt))
    return made
