import pathlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._common import (
    ALPHA, escape, save_figure, verdict_column,
)

def win_tie_loss(win: pd.DataFrame, out: pathlib.Path, fmt: str, alpha=ALPHA,
                 name='win_tie_loss', save=save_figure):
    '''Counted on the Holm-corrected p-value.'''
    if win.empty:
        return []
    df = win.copy()
    df['verdict'] = verdict_column(df, alpha)
    df['group'] = df['host'] + df['dim'].map(
        lambda d: '' if pd.isna(d) else f'_D{int(d)}')

    counts = (df.groupby(['method', 'verdict']).size().unstack(fill_value=0)
              .reindex(columns=['win', 'tie', 'loss'], fill_value=0))
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(10, 0.7 * len(counts) + 2))
    y = np.arange(len(counts))
    left = np.zeros(len(counts))
    for outcome, shade in (('win', '#55A868'), ('tie', '#BBBBBB'), ('loss', '#C44E52')):
        vals = counts[outcome].to_numpy(float)
        ax.barh(y, vals, left=left, color=shade, edgecolor='white',
                label=f'{outcome} ({int(vals.sum())})')
        for yi, (v, start) in enumerate(zip(vals, left)):
            if v:
                ax.text(start + v / 2, yi, f'{int(v)}', ha='center', va='center',
                        color='white' if outcome != 'tie' else 'black')
        left += vals
    ax.set_yticks(y, [escape(str(m)) for m in counts.index])
    ax.set_xlabel(f'problems (Holm-corrected, $\\alpha$ = {alpha})')
    ax.invert_yaxis()
    ax.legend(loc='lower right', ncols=3, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    return [save(fig, out, name, fmt)]

def effect_size(win: pd.DataFrame, out: pathlib.Path, fmt: str, alpha=ALPHA,
                name='effect_size', save=save_figure):
    '''A12 as the probability that a run of the method beats a run of its baseline.'''
    if win.empty or 'a12' not in win:
        return []
    df = win.copy()
    df['group'] = df['host'] + df['dim'].map(
        lambda d: '' if pd.isna(d) else f'_D{int(d)}')
    piv = df.pivot_table(index='group', columns='method', values='a12')
    sig = df.pivot_table(index='group', columns='method', values='p_holm')
    if piv.empty:
        return []

    fig, ax = plt.subplots(figsize=(1.5 + 1.15 * piv.shape[1], 1.5 + 0.5 * piv.shape[0]))
    span = max(abs(np.nanmin(piv.to_numpy()) - 0.5),
               abs(np.nanmax(piv.to_numpy()) - 0.5), 0.05)
    im = ax.imshow(piv.to_numpy(), cmap='RdYlGn', vmin=0.5 - span, vmax=0.5 + span)
    ax.set_xticks(range(piv.shape[1]), [escape(str(c)) for c in piv.columns],
                  rotation=30, ha='right')
    ax.set_yticks(range(piv.shape[0]), [escape(str(i)) for i in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.to_numpy()[i, j]
            if not np.isfinite(v):
                continue
            marked = np.isfinite(sig.to_numpy()[i, j]) and sig.to_numpy()[i, j] <= alpha
            ax.text(j, i, f'{v:.2f}' + ('*' if marked else ''),
                    ha='center', va='center', fontsize=13)
    fig.colorbar(im, ax=ax, shrink=0.8, label='$A_{12}$ (above 0.5 favours the method)')
    ax.set_title(f'* Holm-corrected $p \\leq {alpha}$', fontsize=14)
    return [save(fig, out, name, fmt)]

RATE_ORDER = ('025', '05', '075', 'ann')
RATE_LABEL = {'025': '0.25', '05': '0.50', '075': '0.75', 'ann': '[0.75, 0.05]'}