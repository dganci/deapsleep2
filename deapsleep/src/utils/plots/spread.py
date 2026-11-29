'''Where the runs finished: the box, and the histogram.'''

import os
import random

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from deapsleep.src.utils.acmstyle import save
from deapsleep.src.utils.acmstyle import ensure as acm


class _SpreadPlots:
    '''Where the runs finished: the box, and the histogram.'''

    def lastatbox(self, lastats: dict, targets: list[float] | None = None, seed: int = 123, ngen=0,
        nvar=0) -> None:
        '''Create and save boxplots of final-generation objective function value for each.'''
        mean = np.array(lastats['mean']).T
        med = np.array(lastats['med']).T
        n_obj, n_runs = mean.shape

        acm()
        fig, ax = plt.subplots(figsize=(12, 8))
        offset = 0.2
        box_width = 0.3
        legend_handles = [
            Line2D([0], [0], color='orange', lw=1.5, label='Median'),
            Line2D([0], [0], color='green', lw=1.5, linestyle='--', label='Mean')
        ]

        random.seed(seed)
        colors = [
            f'#{"".join(random.choices("89ABCDEF", k=3))}{"".join(random.choices("89ABCD", k=3))}'
            for _ in range(n_obj)
        ]

        for run_idx in range(n_runs):
            for obj_idx in range(n_obj):
                pos = run_idx + 1 + (obj_idx - (n_obj - 1)/2) * offset
                stats = {
                    'whislo': lastats['min'][run_idx][obj_idx],
                    'q1': lastats['q1'][run_idx][obj_idx],
                    'med': lastats['med'][run_idx][obj_idx],
                    'q3': lastats['q3'][run_idx][obj_idx],
                    'whishi': lastats['max'][run_idx][obj_idx],
                    'mean': lastats['mean'][run_idx][obj_idx],
                }
                ax.bxp(
                    [stats],
                    positions=[pos],
                    widths=box_width,
                    patch_artist=True,
                    boxprops={'facecolor': colors[obj_idx % len(colors)], 'alpha': 0.7},
                    showfliers=False,
                    showmeans=True,
                    meanline=True
                )

        x = np.arange(1, n_runs + 1)
        for obj_idx in range(n_obj):
            ax.plot(x, mean[obj_idx], color='green', linestyle='--', linewidth=1.5, alpha=0.5)
            ax.plot(x, med[obj_idx], color='orange', linestyle='-', linewidth=1.5, alpha=0.5)

        xticks = (np.arange(1, n_runs + 1) if n_runs <= 12
                  else np.arange(5, n_runs + 1, step=5))
        ax.set_xlabel('Run')
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticks)

        ax.set_ylabel('Objective Function Value')

        self._target_lines(ax, targets, legend_handles)

        ax.grid(True, axis='both', linestyle='--', alpha=0.3, color='lightgray')
        ax.legend(handles=legend_handles, loc='best')
        self._titles(ax, 'Last Generation Objective Value Distributions',
                     f'{n_runs} runs | {ngen} generations | {nvar} variables')
        fig_path = os.path.join(self.path, 'last_stats_boxplot.png')
        save(fig, fig_path)
        plt.close(fig)

    def histplot(self, values: list[float], name: str = '') -> None:
        '''Plot histogram (with KDE overlay) of 'values'.'''
        acm()
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(values, bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Values')
        ax.set_ylabel('Absolute Frequency')
        ax.set_title(f'{name} Values Distribution')
        ax.grid(axis='y', linestyle='--', alpha=0.4)

        save(fig, os.path.join(self.path, f'{name}_histplot.png'), dpi=300)
        plt.close(fig)
