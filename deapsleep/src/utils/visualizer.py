import os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib.lines import Line2D
from utils.utils import format_version
from utils.paths import RESULTS_DIR

from deapsleep.src.utils.acmstyle import escape, is_acm, number
from deapsleep.src.utils.plots.fronts import _FrontPlots
from deapsleep.src.utils.plots.runs import _RunPlots
from deapsleep.src.utils.plots.spread import _SpreadPlots

SUBTITLE_FONTSIZE = 18

class Visualizer(_RunPlots, _SpreadPlots, _FrontPlots):
    '''Base class for plotting and saving CSVs in experiment directories.'''

    def __init__(self, probname: str, version: str):
        '''Create output directory structure for this problem/version.'''
        self.probname = probname
        self.version = format_version(version)
        self.path = os.path.join(RESULTS_DIR, probname.replace('.', os.sep), version)
        os.makedirs(self.path, exist_ok=True)

    def saveCSV(self, res: dict, filename: str = '', index_name: str = '') -> None:
        '''Save a dictionary or DataFrame to CSV under self.path.'''
        if not isinstance(res, pd.DataFrame):
            res = pd.DataFrame(res)
        res.index.name = index_name
        res.to_csv(os.path.join(self.path, f'{filename}.csv'), sep=',')

    def _target_lines(self, ax, targets, legend_handles) -> None:
        '''A dashed line per target, and the legend entry that names it.'''
        if targets is None:
            return
        for tval in np.ravel(targets):
            ax.axhline(y=tval, color='red', linestyle='--', linewidth=1)
            legend_handles.append(
                Line2D([0], [0], color='red', lw=1, linestyle='--',
                       label=f'Target = {number(tval)}'))

    def _titles(self, ax, what: str, subtitle: str, size: int = 18, dy: float = 0.02):
        '''Title and subtitle, set on the axes so the layout reserves room for them.'''
        name = escape(self.probname.capitalize())
        rest = escape(f'{self.version} - {what}')
        head = (rf'\textbf{{{name}}} - {rest}' if is_acm()
                else f'{self.probname.capitalize()} - {self.version} - {what}')
        ax.set_title(head, fontsize=size, pad=size * 1.9)
        # an Axes3D reads text(x, y, z, s); text2D is its text in axes coordinates
        put = getattr(ax, 'text2D', ax.text)
        put(0.5, 1.0 + dy, escape(subtitle), transform=ax.transAxes,
            ha='center', va='bottom', fontsize=SUBTITLE_FONTSIZE)
