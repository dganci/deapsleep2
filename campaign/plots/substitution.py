import pathlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._common import escape, save_figure

def _bits(df: pd.DataFrame, n_var: int) -> np.ndarray:
    '''The vectors of these runs as one runs x variables array of 0 and 1.'''
    # a csv reader is free to read 0000000000 as the number zero
    return np.array([[int(b) for b in str(v).zfill(int(n_var))]
                     for v in df['vector']], dtype=int)

def _name(func) -> str:
    '''A function number as it was written, whatever dtype it was read back as.'''
    text = str(func).strip()
    return text[:-2] if text.endswith('.0') else text

def _labels(df: pd.DataFrame) -> dict:
    '''A name per instance, as short as it can be without two sharing one.'''
    pairs = sorted({(str(f), _name(n)) for f, n in zip(df['folder'], df['func'].fillna(''))})
    folders = {folder for folder, func in pairs if func}
    terse = len(folders) == 1
    return {p: (f'F{p[1]}' if terse else f'{p[0]} F{p[1]}') if p[1] else p[0]
            for p in pairs}

def _order(key) -> tuple:
    '''Instances by folder, then by function number rather than by its spelling.'''
    folder, func = key
    return (folder, int(func) if func.isdigit() else 0, func)

def _instances(df: pd.DataFrame):
    '''Each instance of one dimension, labelled, in the order the rows are drawn.'''
    names = _labels(df)
    keyed = df.assign(_key=list(zip(df['folder'].astype(str),
                                    [_name(f) for f in df['func'].fillna('')])))
    for key, group in sorted(keyed.groupby('_key', sort=False),
                             key=lambda pair: _order(pair[0])):
        yield names[key], group

def substitution_heatmap(df: pd.DataFrame, out: pathlib.Path, fmt: str,
                         save=save_figure, stem='substitution'):
    '''How often the preparation scan substitutes 1, per variable, over all the runs.'''
    if df.empty or 'vector' not in df:
        return []
    made = []
    for n_var, at_dim in df.groupby('n_var', sort=True):
        rows, names = [], []
        for name, group in _instances(at_dim):
            rows.append(_bits(group, n_var).mean(axis=0))
            names.append(f'{name} ({len(group)})')
        share = np.vstack(rows)
        fig, ax = plt.subplots(figsize=(max(6.5, 0.22 * int(n_var) + 4.4),
                                       max(2.4, 0.26 * len(names) + 1.4)))
        im = ax.imshow(share, aspect='auto', vmin=0.0, vmax=1.0,
                       cmap='cividis', interpolation='nearest')
        ax.set_yticks(range(len(names)), [escape(n) for n in names])
        ax.set_xticks(range(0, int(n_var), max(1, int(n_var) // 15)))
        ax.set_xlabel('variable')
        fig.colorbar(im, ax=ax, label='share of runs with 1')
        counted = _bits(at_dim, n_var)
        ones = int(counted.sum())
        cells = int(counted.size)
        verdict = '1 never appears' if ones == 0 else f'{ones}/{cells} are 1'
        ax.set_title(escape(f'D = {int(n_var)}, {len(names)} instances, {verdict}'))
        # no tight_layout: the colourbar fixes the layout engine the style set
        made.append(save(fig, out, f'{stem}_D{int(n_var)}', fmt))
    return made

def substitution_runs(df: pd.DataFrame, out: pathlib.Path, fmt: str,
                      save=save_figure, stem='substitution_runs'):
    '''The raw binary vectors, run by run, wherever the runs do not all agree.'''
    if df.empty or 'vector' not in df:
        return []
    made = []
    for n_var, at_dim in df.groupby('n_var', sort=True):
        varying = [(name, group) for name, group in _instances(at_dim)
                   if group['vector'].nunique() > 1]
        if not varying:
            continue
        fig, axes = plt.subplots(len(varying), 1, squeeze=False,
                                 figsize=(max(5.0, 0.22 * int(n_var) + 2.0),
                                          1.6 * len(varying) + 0.8))
        for ax, (name, group) in zip(axes[:, 0], varying):
            ax.imshow(_bits(group, n_var), aspect='auto', vmin=0, vmax=1,
                      cmap='binary', interpolation='nearest')
            ax.set_ylabel(escape(name))
            ax.set_yticks([])
        axes[-1, 0].set_xlabel('variable')
        axes[0, 0].set_title(escape(f'D = {int(n_var)}: black substitutes 1, '
                                    f'one row per run'))
        made.append(save(fig, out, f'{stem}_D{int(n_var)}', fmt))
    return made
