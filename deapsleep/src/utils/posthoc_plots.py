'''The pictures the per-cell comparison draws, kept apart from the numbers.'''

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from deapsleep.src.utils.acmstyle import ensure as acm
from deapsleep.src.utils.acmstyle import escape, number, save, theme

#: the size a panel's second line is set in, everywhere
SUBTITLE_FONTSIZE = 18


class PostHocPlots:
    '''What PostHocAnalysis draws. The analysis is in posthoc.py and needs none of it.'''

    def plot_scatterplot(self, d1, d2, path: str | None = None, filename: str | None = None):
        '''Scatterplot of two distributions side by side, one point per run.'''
        acm()
        v1, v2 = escape(self.v1), escape(self.v2)
        self.d1 = d1
        self.d2 = d2
        df = self._combine_distrib()

        theme('whitegrid')
        g = sns.FacetGrid(df, col='Metric', hue='Version', sharey=False,
                        col_wrap=2, height=4, palette=self.colors)

        g.map_dataframe(sns.scatterplot, x='Run', y='Value', alpha=0.8, s=60)

        for ax, metric in zip(g.axes.flat, df['Metric'].unique()):
            ax.set_title(rf'\textbf{{{escape(str(metric))}}}'
                         if mpl.rcParams.get('text.usetex') else str(metric),
                         fontweight='bold')
            ax.xaxis.get_major_locator().set_params(integer=True)

            if self.symlog_thresh is not None:
                ax.set_yscale('symlog', linthresh=self.symlog_thresh)

            if self.y_lower_range and self.y_upper_range:
                vals = df[df['Metric'] == metric]['Value'].values
                ymin = min(vals.min(), self.y_lower_range[0])
                ymax = max(vals.max(), self.y_upper_range[1])
                ax.set_ylim(ymin, ymax)

        g.set_axis_labels('Run', 'Value')

        fig = g.figure
        fig.suptitle(
            rf"$\bf{{{self.probname.capitalize()}}}$ - {v1} vs. {v2} - "
            'Scatterplot of evaluation metrics per run',
            fontsize=18, x=0.5, y=0.99, ha='center'
        )
        fig.text(
            0.5, 0.945,
            f'{self.ngen} generations | {self.nvar} variables',
            ha='center', va='center', fontsize=SUBTITLE_FONTSIZE
        )

        handles, labels = g.axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc='lower center', bbox_to_anchor=(0.5, -0.02),
            ncol=len(labels)
        )

        fig.subplots_adjust(top=0.88, bottom=0.12)
        
        if path is not None:
            os.makedirs(path, exist_ok=True)
            save(fig, os.path.join(path, filename), dpi=300)

    def plot_boxplots(self, path: str, filename: str, obj: int = 0):
        '''Plot side-by-side boxplots of best objective values per run/version.'''
        runs = sorted(self.grouped['Run'].unique())
        n_best = int(self.grouped[f'{self.fitness_cols[obj]}_Count'].unique()[0])
        acm()
        group_centers = np.arange(len(runs))
        v1, v2 = escape(self.v1), escape(self.v2)
        box_width = 0.4

        fig, ax_main = plt.subplots(figsize=(12, 8))
        axes = (ax_main,)

        for ax in axes:
            for i, run in enumerate(runs):
                for j, version in enumerate([self.v1, self.v2]):
                    subset = self.grouped.query('Run == @run and Version == @version')
                    if subset.empty:
                        continue
                    row = subset.iloc[0]
                    stats = {
                        'label': f'Run {run} {version}',
                        'whislo':  row[f'{self.fitness_cols[obj]}_Min'],
                        'q1':      row[f'{self.fitness_cols[obj]}_Q1'],
                        'q3':      row[f'{self.fitness_cols[obj]}_Q3'],
                        'med':     row[f'{self.fitness_cols[obj]}_Median'],
                        'whishi':  row[f'{self.fitness_cols[obj]}_Max'],
                        'mean':    row[f'{self.fitness_cols[obj]}_Mean'],
                        'fliers':  np.array([])
                    }
                    pos = group_centers[i] + (j - 0.5) * box_width
                    ax.bxp([stats],
                        positions=[pos],
                        widths=box_width,
                        patch_artist=True,
                        boxprops=dict(facecolor=self.colors.get(version, 'lightgray'), alpha=0.7),
                        showfliers=False,
                        showmeans=True,
                        meanline=True,
                        meanprops={'color': 'black', 'linestyle': '--', 'linewidth': 1.5},
                        medianprops={'color': 'black', 'linewidth': 2})

        btm_ax = axes[-1]
        btm_ax.set_xticks(group_centers)
        step = 1 if len(runs) <= 12 else 5
        btm_ax.set_xticklabels([
            str(r) if r == 1 or r % step == 0
            or (r == len(runs) and r % step > step // 2) else ''
            for r in runs])
        for x in range(1, len(runs)):
            btm_ax.axvline(x=x - 0.5, color='gray', linestyle=':', alpha=0.5)
        btm_ax.grid(axis='y', linestyle='--', alpha=0.7)
                
        handles = [
            Patch(facecolor=self.colors.get(self.v1, 'lightgray'), alpha=0.7, label=v1),
            Patch(facecolor=self.colors.get(self.v2, 'lightgray'), alpha=0.7, label=v2),
            Line2D([0], [0], color='black', linestyle='--', label='Mean'),
            Line2D([0], [0], color='black', linewidth=2, label='Median')
        ]

        for tval in (self.targets or []):
            btm_ax.axhline(y=float(tval), color='red', linestyle='--', linewidth=1)
            handles.append(Line2D([0], [0], color='red', lw=1, linestyle='--',
                                  label=f'Target = {number(tval)}'))

        if self.targets:
            target = float(min(self.targets))
            lo, hi = btm_ax.get_ylim()
            span = hi - min(lo, target)
            btm_ax.set_ylim(min(lo, target) - 0.05 * (span if span > 0 else 1.0), hi)

        btm_ax.legend(handles=handles, loc='best')

        titlepos = btm_ax.get_position().x0 + btm_ax.get_position().width * 0.5
        fig.suptitle(
            rf"$\bf{{{self.probname.capitalize()}}}$ - {v1} vs. {v2} - Hall of Fame Distributions",
            fontsize=SUBTITLE_FONTSIZE, x=titlepos, y=0.995, ha='center'
        )
        fig.text(
            0.5, 0.945,
            f'Boxplot of the best {n_best} objective values per run - '
            f'{len(runs)} runs | {self.ngen} generations | {self.nvar} variables',
            ha='center', va='center', fontsize=SUBTITLE_FONTSIZE
        )
        btm_ax.set_xlabel('Run')
        btm_ax.set_ylabel('Objective Value')

        save(fig, os.path.join(path, filename), dpi=300)
        plt.close(fig)
