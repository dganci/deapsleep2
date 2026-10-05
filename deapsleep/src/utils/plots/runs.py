'''How the objective moved over a run, and where the targets are.'''

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from deapsleep.src.utils.acmstyle import save
from deapsleep.src.utils.acmstyle import ensure as acm


class _RunPlots:
    '''How the objective moved over a run, and where the targets are.'''

    def plotEvolution(self, evols: dict, stat: str,
                      targets: list[float] | None = None, agg_op: str | None = None,
                      agg_log: object | None = None, xstep: float = 0.1, ngen=0, nvar=0,
                      on_evals: bool = False) -> None:
        '''Plots and saves multiple objective function values evolutions.'''
        acm()
        fig, ax = plt.subplots(figsize=(12, 8))

        legend_handles = []
        n_runs = len(evols[stat])
        cmap = plt.get_cmap('viridis')
        colors = cmap(np.linspace(0, 1, n_runs))

        for i, series in enumerate(evols[stat]):
            x = evols['nevals'][i] if on_evals else range(len(series))
            ax.plot(
                x,
                series,
                color=colors[i],
                linestyle='-',
                linewidth=0.4,
                marker='.',
                alpha=0.25
            )

        if agg_log is not None:
            trend = np.array(agg_log.select(stat))
            x = agg_log.select('nevals') if on_evals else range(len(trend))
            ax.plot(x, trend, color='black', alpha=0.8)
            legend_handles.append(
                Line2D([0], [0], color='black', lw=1, label=f'Tendency ({agg_op})')
            )

        if on_evals:
            ax.set_xlabel('Evaluations (log scale)', fontdict={'fontsize': 22})
            ax.tick_params(axis='x', labelsize=22)
            subtitle = f'{n_runs} runs | {int(max(x))} evaluations | {nvar} variables'
        else:
            last_len = len(evols[stat][-1])
            xticks = list(range(0, last_len, max(1, int(last_len * xstep))))
            if xticks[-1] != last_len - 1:
                xticks.append(last_len - 1)
            ax.set_xlabel('Generation (log scale)', fontdict={'fontsize': 22})
            ax.set_xticks(xticks)
            ax.set_xticklabels(xticks, fontdict={'fontsize': 22})
            subtitle = f'{n_runs} runs | {ngen} generations | {nvar} variables'

        ax.set_xscale('log')
        every = np.concatenate([np.ravel(s) for s in evols[stat]])
        every = every[np.isfinite(every)]
        finite = np.abs(every[every != 0])
        if finite.size:
            ax.set_yscale('symlog', linthresh=max(finite.min(), 1e-16))
            # Only as far below zero as something actually goes. The threshold is
            # the smallest value seen, so on a suite that reaches 1e-16 the
            # negative half of a symlog axis is sixteen empty decades - four
            # fifths of the picture - when nothing is negative at all.
            if (every >= 0).all():
                ax.set_ylim(bottom=0.0)

        ax.set_ylabel('Objective Value', fontdict={'fontsize': 22})
        ax.tick_params(axis='y', labelsize=22)  

        self._target_lines(ax, targets, legend_handles)

        ax.grid(True, axis='both', linestyle='--', alpha=0.3, color='lightgray')
        ax.legend(handles=legend_handles, loc='best', fontsize=22)
    
        self._titles(ax, 'Objective Value Evolutions', subtitle, size=22)
        save(fig, os.path.join(self.path, 'evolution.png'))
        plt.close(fig)
