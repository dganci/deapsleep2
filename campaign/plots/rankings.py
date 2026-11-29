import pathlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._common import (
    FRIEDMAN_STATS, colour, escape, save_figure,
)

def cliques(ranks, cd: float) -> list[tuple[int, int]]:
    '''The maximal runs of sorted ranks that lie within CD of each other (Demsar 2006).'''
    ranks = np.asarray(ranks, float)
    out, reach = [], 0
    for i in range(len(ranks)):
        j = i + int(np.sum(ranks[i + 1:] - ranks[i] < cd))
        if j > i and j > reach:
            out.append((i, j))
            reach = j
    return out

def critical_difference(friedman: pd.DataFrame, out: pathlib.Path, fmt: str,
                        prefix='critical_difference', save=save_figure):
    '''One diagram per row of friedman.csv.'''
    made = []
    meta = set(FRIEDMAN_STATS)
    for name, row in friedman.iterrows():
        methods = [c for c in friedman.columns if c not in meta]
        ranks = pd.to_numeric(row[methods], errors='coerce').dropna()
        if ranks.empty:
            continue
        cd = float(row.get('critical_difference', float('nan')))
        ranks = ranks.sort_values()

        n = len(ranks)
        half = (n + 1) // 2
        groups = cliques(ranks, cd) if np.isfinite(cd) else []
        room = 0.25 * len(groups)
        fig, ax = plt.subplots(figsize=(9.5, 1.9 + 0.55 * half + room))

        lo, hi = 0.75, n + 0.25
        ax.set_xlim(hi, lo)
        axis_y = half + 1.0 + room
        ax.set_ylim(0.1, axis_y + 1.1)
        ax.spines[['left', 'right', 'bottom']].set_visible(False)
        ax.get_yaxis().set_visible(False)
        ax.xaxis.set_ticks_position('top')
        ax.spines['top'].set_position(('data', axis_y))

        for i, (method, rank) in enumerate(ranks.items()):
            right = i < half
            slot = i if right else n - 1 - i
            y = axis_y - room - 0.55 - 0.55 * slot
            edge = lo - 0.02 if right else hi + 0.02
            ax.plot([rank, rank], [y, axis_y], color=colour(method), lw=1.5)
            ax.plot([rank, edge], [y, y], color=colour(method), lw=1.5)
            ax.text(edge - 0.04 if right else edge + 0.04, y,
                    f'{escape(str(method))} ({rank:.2f})',
                    ha='left' if right else 'right', va='center', fontsize=15)

        if np.isfinite(cd):
            best = float(ranks.iloc[0])
            ax.plot([best, best + cd], [axis_y + 0.55] * 2, color='k', lw=3.5,
                    solid_capstyle='butt', clip_on=False)
            ax.text(best + cd / 2, axis_y + 0.65, f'CD = {cd:.2f}',
                    ha='center', va='bottom', fontsize=15)
        for k, (i, j) in enumerate(groups):
            y = axis_y - 0.25 - 0.25 * k
            ax.plot([ranks.iloc[i] - 0.05, ranks.iloc[j] + 0.05], [y, y], color='k',
                    lw=3.5, solid_capstyle='butt')

        p = float(row.get('p', float('nan')))
        n = int(row.get('problems', 0))
        ax.set_xlabel(f'average rank over {n} problems'
                      + (f'   (Friedman $p$ = {p:.3g})' if np.isfinite(p) else ''))
        fig.suptitle(escape(str(name)), y=1.06)
        made.append(save(fig, out, f'{prefix}_{name}', fmt))
    return made