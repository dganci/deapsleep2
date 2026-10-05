'''The Pareto front, and exploration against exploitation.'''

import os
import pickle
import warnings

import numpy as np
import matplotlib.pyplot as plt

from deapsleep.src.utils.acmstyle import save
from deapsleep.src.utils.acmstyle import ensure as acm


class _FrontPlots:
    '''The Pareto front, and exploration against exploitation.'''

    def plotPareto(
        self,
        paretos: list[tuple],
        true_pareto: np.ndarray | None = None,
        targets: tuple[float, ...] | None = None,
        n_runs: int | None = None,
        ngen: int | None = None,
        nvar: int | None = None
        ) -> None:
        '''Plot observed Pareto fronts (scatter + line) for each run in 'paretos'.'''
        fronts = [np.atleast_2d(np.asarray(f, float)) for f in paretos]
        d = min(fronts[0].shape[1], 3) if fronts else 2
        acm()
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d') if d == 3 else fig.add_subplot(111)

        for front in fronts:
            front = front[np.argsort(front[:, 0])]
            ax.scatter(*front.T[:d], alpha=0.3, marker='.')
            if d == 2:
                ax.plot(*front.T[:2], alpha=0.3, linestyle='-', linewidth=1)
        ax.scatter(*([[]] * d), c='gray', marker='.', label='Observed Pareto Front')

        if true_pareto is not None:
            true_pareto = np.atleast_2d(np.asarray(true_pareto, float))
            style = dict(c='black', marker='2', label='Theoretical Pareto Front')
            if d == 2:
                ax.plot(*true_pareto.T[:2], **style)
            else:
                ax.scatter(*true_pareto.T[:3], s=6, **style)

        if targets is not None:
            ax.scatter(*[[t] for t in np.ravel(targets)[:d]],
                       c='red', marker='*', s=200, label='Target')

        for i, setter in enumerate(('set_xlabel', 'set_ylabel', 'set_zlabel')[:d]):
            getattr(ax, setter)(f'{("1st", "2nd", "3rd")[i]} Objective')
        ax.grid(True, linestyle='--', alpha=0.3, color='lightgray')
        ax.legend(loc='best')

        self._titles(ax, 'Pareto Fronts',
                     f'{n_runs} runs | {ngen} generations | {nvar} variables'
                     if None not in (n_runs, ngen, nvar) else '')
        save(fig, os.path.join(self.path, 'pareto.png'), dpi=300)
        plt.close(fig)

    def xpl_xpt_plot(self):
        '''Compute and plot exploration vs exploitation.'''
        try:
            with open(os.path.join(self.path, 'populations.pkl'), 'rb') as f:
                pops = pickle.load(f)
        except FileNotFoundError:
            warnings.warn(
                'populations.pkl not found: skipping plotting.',
                RuntimeWarning
            )
            return
        
        n_var = len(pops[0][0])
        DIV = []
        for pop in pops:
            Div_js = []
            for j in range(n_var):
                dist_sum = 0
                x_js = [ind[j] for ind in pop]
                x_j_median = np.median(x_js)
                for x_j in x_js:
                    dist_sum += abs(x_j_median - x_j)
                Div_js.append(dist_sum/len(x_js))
            DIV.append(sum(Div_js)/n_var)

        Div_max = max(DIV)

        xpls, xpts, ids = [], [], []
        for i in range(len(pops)):
            Div = DIV[i]
            xpl = (Div/Div_max)*100
            xpls.append(xpl)
            xpt = (abs(Div-Div_max)/Div_max)*100
            xpts.append(xpt)
            ids.append(max(xpl-xpt, 0))

        gens = list(range(len(xpls)))

        acm()
        fig = plt.figure(figsize=(8, 5))
        plt.plot(gens, xpls, label=f'XPL (Avg {np.mean(xpls):.2f})', linewidth=2)
        plt.plot(gens, xpts, label=f'XPT (Avg {np.mean(xpts):.2f})', linewidth=2)
        plt.plot(gens, ids, label='Incremental-Decremental', linewidth=2)

        plt.xlabel('Generation')
        plt.ylabel('Percentage')
        plt.title(
            f'{self.probname.capitalize()} - {self.version}, {n_var} variables',
            fontweight='bold'
        )
        plt.legend()
        plt.grid(True)
        save(fig, os.path.join(self.path, 'xpl-xpt.png'))
        plt.close(fig)
