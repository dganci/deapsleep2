import pathlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ._common import acm, escape, kind_labels, save_figure

FLOOR = 1e-9 # < 1e-8 means solved

PUBLISHED = '#4C72B0'
PUBLISHED_DARK = '#2F4E7E'
INSIDE = '#55A868'
BELOW = '#3C7D5A'
ABOVE = '#C44E52'
MEASURED_EDGE = '#6E6E6E'

def _runs(frame: pd.DataFrame, column: str, fallback) -> int | None:
    return int(frame[column].iloc[0]) if column in frame else fallback

def _sides(frame: pd.DataFrame) -> tuple:
    '''Which functions agree, which fell below every published run, which above.'''
    inside = frame['verdict'].isin(['solved', 'in range']).to_numpy()
    reached = frame['reached'].to_numpy(float)
    below = (reached < frame['ref_best'].to_numpy(float)) & ~inside
    return inside, below, ~inside & ~below

def _reference(ax, x, frame, runs, long_name) -> None:
    '''The band the host's own authors' numbers occupy, whatever kind of table it is.'''
    lo = np.maximum(frame['ref_best'].to_numpy(float), FLOOR)
    hi = np.maximum(frame['ref_worst'].to_numpy(float), FLOOR)
    ax.fill_between(x, lo, hi, step='mid', alpha=0.28, color=PUBLISHED, lw=0,
                    zorder=1, label=escape(f'{long_name}: range of {runs} runs'))
    ax.plot(x, np.maximum(frame['ref_median'].to_numpy(float), FLOOR), 'o', ms=9,
            mfc='none', mew=1.6, color=PUBLISHED_DARK, zorder=7,
            label=escape(f'{long_name}: median'))

def _measured_range(ax, x, frame, runs) -> None:
    '''The spread here, where the check recorded it.'''
    if not {'reached_best', 'reached_worst'} <= set(frame.columns):
        return
    lo = np.maximum(frame['reached_best'].to_numpy(float), FLOOR)
    hi = np.maximum(frame['reached_worst'].to_numpy(float), FLOOR)
    how_many = f' of {runs} runs' if runs else ''
    ax.fill_between(x, lo, hi, step='mid', facecolor='none', lw=0, hatch='///',
                    edgecolor=MEASURED_EDGE, alpha=0.9, zorder=2,
                    label=escape(f'measured here: range{how_many}'))

def _measured_medians(ax, x, frame, reference_runs, short_name) -> None:
    '''One marker per function, shaped by where it fell against the reference range.'''
    reached = np.maximum(frame['reached'].to_numpy(float), FLOOR)
    inside, below, above = _sides(frame)
    n = reference_runs
    ax.plot(x[inside], reached[inside], 'D', ms=6, color=INSIDE, zorder=5,
            label=escape(f'measured here: median inside the {short_name} range '
                         f'({int(inside.sum())})'))
    if below.any():
        ax.plot(x[below], reached[below], 'v', ms=10, color=BELOW, zorder=6,
                label=escape(f'measured here: median below all {n} {short_name} '
                             f'runs ({int(below.sum())})'))
    if above.any():
        ax.plot(x[above], reached[above], '^', ms=10, color=ABOVE, zorder=6,
                label=escape(f'measured here: median above all {n} {short_name} '
                             f'runs ({int(above.sum())})'))

def _floor_line(ax, lowest) -> None:
    if lowest <= 1e-6:
        ax.axhline(1e-8, color='k', lw=0.9, ls=':', zorder=0)
        ax.text(0.004, 1e-8, escape('1e-8'), fontsize=11, va='bottom',
                transform=ax.get_yaxis_transform())
    else:
        ax.set_ylim(bottom=lowest / 3.0)

def baseline_vs_reference(check: pd.DataFrame, out: pathlib.Path, fmt: str,
                          save=save_figure, xlabel='CEC2017 function',
                          ylabel='error $f(x) - f^*$', stem='baseline_vs_reference'):
    '''The baseline measured here against its reference, per host and dimension.'''
    if check.empty or 'ref_best' not in check:
        return []
    if 'host' not in check:
        check = check.assign(host='baseline')
    made = []
    for (host, dim), group in check.groupby(['host', 'dim'], dropna=False):
        frame = group[group['verdict'] != 'missing'].sort_values('func')
        if frame.empty:
            continue
        published_runs = _runs(frame, 'ref_runs', 51)
        measured_runs = _runs(frame, 'runs', None)

        kind = (str(frame['ref_kind'].iloc[0]) if 'ref_kind' in frame
                else 'unstated')
        long_name, short_name = kind_labels(kind)

        acm()
        fig, ax = plt.subplots(figsize=(12, 5.6))
        x = np.arange(len(frame))
        _reference(ax, x, frame, published_runs, long_name)
        _measured_range(ax, x, frame, measured_runs)
        _measured_medians(ax, x, frame, published_runs, short_name)

        ax.set_yscale('log')
        _floor_line(ax, float(min(
            np.maximum(frame['ref_best'].to_numpy(float), FLOOR).min(),
            np.maximum(frame['reached'].to_numpy(float), FLOOR).min())))
        # a multi-objective check has problem names where a CEC one has numbers
        ticks = ([str(v) for v in frame['label']] if 'label' in frame
                 else [f'{int(f)}' for f in frame['func']])
        turned = max(len(t) for t in ticks) > 4
        ax.set_xticks(x, ticks, fontsize=11, rotation=45 if turned else 0,
                      ha='right' if turned else 'center')
        ax.set_xlabel(escape(xlabel))
        
        ax.set_ylabel(ylabel)
        ax.spines[['top', 'right']].set_visible(False)

        ax.legend(frameon=False, ncols=2, fontsize=11, loc='upper left',
                  bbox_to_anchor=(0, -0.24 if turned else -0.11))
        measured = f'{measured_runs} runs' if measured_runs else 'this run'
        where = f', D = {int(dim)}' if int(dim) else ''
        ax.set_title(escape(f'{str(host).split("_")[0]}{where} - '
                            f'measured here ({measured}) against '
                            f'{published_runs} {short_name} runs'), fontsize=15)
        name = (f'{stem}_{host}' if not int(dim)
                else f'{stem}_{host}_D{int(dim)}')
        made.append(save(fig, out, name, fmt))
    return made
