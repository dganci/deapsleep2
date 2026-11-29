# CEC 2026 U-score: accuracy and speed (scored over every pair of trials)

import os
import numpy as np
import pandas as pd

from .so_metrics import CEC_ZERO, scalars

def best_so_far(values, floor: float = CEC_ZERO) -> np.ndarray:
    '''A run's best-so-far error, under the report's precision cutoff.'''
    best = np.minimum.accumulate(np.asarray(values, float))
    return np.where(best <= floor, 0.0, best)

def on_grid(nevals, values, grid) -> np.ndarray:
    '''Step-resample a run onto shared evaluation cut-points.'''
    values = np.asarray(values, float)
    idx = np.searchsorted(np.asarray(nevals), np.asarray(grid), side='right') - 1
    return values[np.clip(idx, 0, len(values) - 1)]

def pair_points(traces) -> tuple[np.ndarray, np.ndarray]:
    '''The accuracy and speed points each trial wins against every other one.'''
    # The score uses a cumulative convergence trace. if it contains raw per-generation
    # values, it converts them to the best value found so far, otherwise nothing.
    traces = np.minimum.accumulate(
        np.atleast_2d(np.asarray(traces, float)), axis=1)
    final = traces[:, -1]
    n = len(final)

    # crossing[i, j]: the first cut-point at which trial i reached j's final value
    crossing = np.empty((n, n), dtype=int)
    for i in range(n):
        crossing[i] = np.searchsorted(-traces[i], -final, side='left')

    own = np.diag(crossing).copy()          # each trial's own stagnation point
    higher = final[:, None] >= final[None, :]
    mine = np.where(higher, own[:, None], crossing)
    theirs = np.where(higher, crossing.T, own[None, :])

    accuracy = 0.5 * (np.sign(final[None, :] - final[:, None]) + 1.0)
    speed = 0.5 * (np.sign(theirs - mine) + 1.0)
    np.fill_diagonal(accuracy, 0.0)         # a trial is not compared to itself
    np.fill_diagonal(speed, 0.0)
    return accuracy.sum(axis=1), speed.sum(axis=1)

def _column(log, key: str) -> np.ndarray:
    '''One logbook column, whatever the run was handed back as.'''
    if hasattr(log, 'select'):
        values = log.select(key)
    else:
        frame = log if isinstance(log, pd.DataFrame) else pd.DataFrame(log)
        values = frame[key]
    return scalars(values)

def shared_grid(runs, points: int = 1001) -> np.ndarray:
    '''Evaluation cut-points every run of every version reached.'''
    spans = []
    for version, logs in runs.items():
        for log in logs:
            spent = _column(log, 'nevals')
            if not len(spent):
                raise ValueError(f'a run of {version!r} logged no generation')
            spans.append((spent[0], spent[-1]))
    if not spans:
        raise ValueError('no runs to score')
    lo = max(start for start, _ in spans)
    hi = min(end for _, end in spans)
    if hi < lo:
        raise ValueError(f'the runs share no evaluation range: [{lo}, {hi}]')
    if hi == lo:
        return np.asarray([lo], float)
    return np.linspace(lo, hi, int(points))

class UScore:
    '''The U-score of several versions on one problem: accuracy, speed and their sum.'''

    def __init__(self, runs: dict, stat: str = 'min', points: int = 1001,
                 grid=None):
        self.runs = runs
        self.stat = stat
        self.grid = shared_grid(runs, points) if grid is None else np.asarray(grid)
        self._compute_results()

    def traces(self) -> tuple[np.ndarray, list]:
        '''Every trial of every version, on the shared grid, with its owner.'''
        rows, owner = [], []
        for version, logs in self.runs.items():
            for log in logs:
                series = best_so_far(_column(log, self.stat))
                rows.append(on_grid(_column(log, 'nevals'), series, self.grid))
                owner.append(version)
        return np.vstack(rows), owner

    def _compute_results(self) -> None:
        '''Pool the trials, score every pair, then hand each version its points.'''
        traces, owner = self.traces()
        accuracy, speed = pair_points(traces)
        owner = np.asarray(owner)

        records = {}
        for version in self.runs:
            held = owner == version
            records[version] = {
                'Trials': int(held.sum()),
                'Accuracy': float(accuracy[held].sum()),
                'Speed': float(speed[held].sum()),
                'U-score': float(accuracy[held].sum() + speed[held].sum()),
            }
        self.df = pd.DataFrame.from_dict(records, orient='index')
        self.df['Rank'] = self.df['U-score'].rank(ascending=False,
                                                  method='min').astype(int)

    def save_csv(self, path: str, filename: str) -> None:
        '''Save the table to CSV.'''
        self.df.to_csv(os.path.join(path, filename))

    def save_markdown(self, path: str, filename: str) -> None:
        '''Save the table in Markdown format.'''
        with open(os.path.join(path, filename), 'w') as handle:
            handle.write(self.df.to_markdown(tablefmt='grid'))
