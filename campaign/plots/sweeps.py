import pathlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._common import (
    colour, escape, key,
    save_figure,
)

RATE_ORDER = ('025', '05', '075', 'ann') # 'ann' = 'annealed'
RATE_LABEL = {'025': '0.25', '05': '0.50', '075': '0.75',
              'ann': '[0.75, 0.05]'}

def rate_sensitivity(tab: pd.DataFrame, out: pathlib.Path, fmt: str, save=save_figure):
    '''Median error against the dropout rate, one line per host and dimension.'''
    if tab.empty or 'rate' not in tab:
        return []
    rated = tab[tab['rate'].notna()]
    if rated.empty:
        return []
    base = (tab[tab['method'].map(key) == 'base']
            .groupby(['host', 'dim', 'func'])['Median'].median())

    fig, ax = plt.subplots(figsize=(8, 5.5))
    drawn = 0
    for (host, dim), g in rated.groupby(['host', 'dim'], dropna=False):
        xs, ys = [], []
        for rate in RATE_ORDER:
            cells = g[g['rate'] == rate]
            if cells.empty:
                continue
            ratio = []
            for _, r in cells.iterrows():
                b = base.get((r['host'], r['dim'], r['func']))
                if b is None or not np.isfinite(b) or b <= 0:
                    continue
                ratio.append(float(r['Median']) / float(b))
            if ratio:
                xs.append(RATE_LABEL[rate])
                ys.append(float(np.median(ratio)))
        if len(xs) > 1:
            ax.plot(xs, ys, marker='o', lw=1.8,
                    label=escape(f'{host} D={int(dim)}' if pd.notna(dim) else str(host)))
            drawn += 1
    if not drawn:
        plt.close(fig)
        return []
    ax.axhline(1.0, color='k', lw=1, ls='--')
    ax.text(0.01, 1.0, 'baseline', transform=ax.get_yaxis_transform(),
            va='bottom', fontsize=13)
    ax.set_xlabel('dropout rate' + (r' (\texttt{--indD\_rate})'
                                    if escape('&') != '&' else ' (--indD_rate)'))
    ax.set_ylabel('median error / baseline')
    ax.set_yscale('log')
    ax.legend(frameon=False, ncols=2)
    ax.spines[['top', 'right']].set_visible(False)
    return [save(fig, out, 'rate_sensitivity', fmt)]

def ablation(tab: pd.DataFrame, out: pathlib.Path, fmt: str, save=save_figure):
    '''The ablation cells by average rank.'''
    if tab.empty:
        return []
    named = tab['method'].map(key)
    abl = tab[named.astype(str).str.startswith('abl-')
              | named.isin(['idrop', 'pdrop', 'base', 'ipdrop1'])]
    if abl.empty or abl['method'].nunique() < 3:
        return []
    from scipy.stats import rankdata
    piv = abl.pivot_table(index=['problem', 'func', 'dim'], columns='method',
                          values='Median').dropna()
    if piv.empty or piv.shape[1] < 2:
        return []
    ranks = pd.Series(np.apply_along_axis(rankdata, 1, piv.to_numpy()).mean(axis=0),
                      index=piv.columns).sort_values()

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(ranks) + 2))
    y = np.arange(len(ranks))
    ax.barh(y, ranks.to_numpy(), color=[colour(m) for m in ranks.index],
            edgecolor='white')
    for yi, v in enumerate(ranks.to_numpy()):
        ax.text(v + 0.04, yi, f'{v:.2f}', va='center')
    ax.set_yticks(y, [escape(str(m)) for m in ranks.index])
    ax.invert_yaxis()
    ax.set_xlabel(f'average rank over {piv.shape[0]} problem instances (lower is better)')
    ax.spines[['top', 'right']].set_visible(False)
    return [save(fig, out, 'ablation', fmt)]