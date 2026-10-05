import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
import argparse
from collections import defaultdict
from deapsleep.src.utils import Visualizer
from utils.utils import load_logbooks, ref_front
from utils.paths import RESULTS_DIR

XAXIS = ('auto', 'evals', 'gens') # --xaxis params

class Plotter(Visualizer):
    '''Extend Visualizer to plot stored logbooks.'''
    def __init__(self, problem: str, version: str):
        super().__init__(problem, version)
        self.path = os.path.join(RESULTS_DIR, problem.replace('.', os.sep), version)

    def getdata(self, hof_path: str, log_list_path: str, log_agg_path: str):

        with open(hof_path, 'rb') as f:
            self.hof = pickle.load(f)
        with open(log_list_path, 'rb') as f:
            self.loglist = pickle.load(f)
        with open(log_agg_path, 'rb') as f:
            self.log_agg = pickle.load(f)

        self.statres = defaultdict(list)
        self.lastats = defaultdict(list)

        stat_keys = self.loglist[0].header

        for key in stat_keys:
            self.statres[key] = [log.select(key) for log in self.loglist]
            self.lastats[key] = [series[-1] for series in self.statres[key]]
        self.ngen = len(self.loglist[0])

        ffirst = next((archive[0] for archive in self.hof['best'] if len(archive)),
                      None)
        if ffirst is None:
            raise ValueError(
                f'every run of {self.version} archived nothing, so there is '
                'nothing to plot. On a constrained problem this means no run '
                'found a feasible solution.')
        self.nvar = len(ffirst)
        self.nobj = len(ffirst.fitness.values)
        self.paretos = [
            [tuple(ind.fitness.values) for ind in archive] 
            for archive in self.hof['best']
        ]

    def plot(self, stat: str = 'min', op: str = 'median', xpl_xpt=False, xaxis: str = 'auto'):
        '''Plot results.'''
        has_nevals = 'nevals' in self.loglist[0].header
        if xaxis == 'auto':
            budget_based = os.path.exists(os.path.join(self.path, 'budget_gen_map.csv'))
            on_evals = has_nevals and budget_based
        else:
            on_evals = xaxis == 'evals' and has_nevals
        try:
            with open(os.path.join(self.path, 'problem_instance.pkl'), 'rb') as f:
                p = pickle.load(f)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                'Problem instance file not found. '
                "Ensure that 'problem_instance.pkl' is present in the results folder."
            ) from e

        try:
            targets = p.ideal_point()
        except Exception:
            targets = None

        self.lastatbox(
            self.lastats, 
            targets=targets, 
            ngen=self.ngen, 
            nvar=self.nvar
        )

        if self.nobj == 1:
            self.plotEvolution(
                self.statres,
                stat,
                targets=targets,
                agg_op=op,
                agg_log=self.log_agg,
                ngen=self.ngen,
                nvar=self.nvar,
                on_evals=on_evals
            )
        else:
            n_runs = len(self.paretos)
            self.plotPareto(
                self.paretos, 
                targets=targets, 
                true_pareto=ref_front(p), 
                n_runs=n_runs, 
                nvar=self.nvar, 
                ngen=self.ngen
            )

        if xpl_xpt:
            self.xpl_xpt_plot()
        
        if hasattr(p, 'cities'):
            from pymoo.problems.single.traveling_salesman import visualize
            bests = [
                r[0]
                for r in self.hof['best']
            ]
            bestfits = np.array([
                ind.fitness.values[0] 
                for ind in bests]
            )
            idx = np.argmin(np.abs(bestfits - np.median(bestfits)))
            visualize(p, bests[idx], show=False)

            plt.savefig(os.path.join(self.path, 'tsp_median_best.png'), dpi=300,
                bbox_inches='tight')
            plt.close()

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Plot stored logbooks from experiments.')

    parser.add_argument('--problem', type=str, required=True,
                        help='Problem name, as the results folder is called (e.g. ackley).')
    
    parser.add_argument('--version', type=str, required=True,
                        help='Experiment version (default: base).')
    
    parser.add_argument('--hof', type=str, help='Path to Hall of Fame file (pickle).')
    parser.add_argument('--logs', type=str, help='Path to list of logbooks file (pickle).')
    parser.add_argument('--agg', type=str, help='Path to aggregated logbook file (pickle).')

    parser.add_argument('--stat', type=str, default='min',
                        help='Statistic to plot (default: min).')
    parser.add_argument('--op', type=str, default='median',
                        help='Aggregation operator (mean or median).')
    parser.add_argument('--xpl_xpt', type=str, default='False',
                        help='Flag for exploration vs exploitation plot (True/False).')
    parser.add_argument('--xaxis', type=str, default='auto', choices=XAXIS,
                        help="Evolution plot x-axis: 'auto', 'evals' or 'gens'.")

    parser.add_argument('-i', '--internal', action='store_true',
                        help='Load internal result files automatically.')
    
    args = parser.parse_args()

    def build_path(filename):
        folder = args.problem.replace('.', os.sep)
        return os.path.join(RESULTS_DIR, folder, args.version, filename)

    if args.internal:
        hof_path, log_list_path, log_agg_path = load_logbooks(
            args.problem, args.version, log_agg=f'log_{args.op}.pkl'
        )
    else:
        hof_path = args.hof or build_path('hof.pkl')
        log_list_path = args.logs or build_path('log_list.pkl')
        log_agg_path = args.agg or build_path(f'log_{args.op}.pkl')

    plotter = Plotter(args.problem, args.version)
    plotter.getdata(hof_path, log_list_path, log_agg_path)
    xpl_xpt = str(args.xpl_xpt).strip().lower() in ('1', 'true', 'yes')
    plotter.plot(args.stat, args.op, xpl_xpt, xaxis=args.xaxis.strip().lower())