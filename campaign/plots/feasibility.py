import pathlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._common import escape, save_figure

def feasibility(table: pd.DataFrame, out: pathlib.Path, fmt: str,
                name='mo_feasibility', save=save_figure):
    '''The share of runs ending with a feasible front, where some method falls short.'''
    if table.empty:
        return []
    short = table[(table < 100).any(axis=1)]
    if short.empty:
        return []
    values = short.to_numpy(float)

    fig, ax = plt.subplots(figsize=(1.5 + 1.15 * short.shape[1], 1.5 + 0.5 * short.shape[0]))
    im = ax.imshow(values, cmap='RdYlGn', vmin=0, vmax=100)
    ax.set_xticks(range(short.shape[1]), [escape(str(c)) for c in short.columns],
                  rotation=30, ha='right')
    ax.set_yticks(range(short.shape[0]), [escape(str(i)) for i in short.index])
    for i in range(short.shape[0]):
        for j in range(short.shape[1]):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f'{values[i, j]:.0f}', ha='center', va='center', fontsize=13)
    fig.colorbar(im, ax=ax, shrink=0.8, label='runs ending feasible (%)')
    return [save(fig, out, name, fmt)]
