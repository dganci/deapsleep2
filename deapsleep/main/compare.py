import os
import pickle
import argparse
import numpy as np
import deapsleep.main as d_
from warnings import warn
from deap.tools import uniform_reference_points
from deapsleep.src.core._evolver_constraints import ConstraintMixin
from utils.paths import RESULTS_DIR
from utils.utils import ref_front
from ._compare_reports import ReportMixin
from ._compare_stats import (  # noqa: F401
    LOWER_IS_BETTER, a12, wilcoxon,
)

def single_objective_optimum(problem, targets):
    '''Returns the analytical optimum (pymoo)'''
    f_star = getattr(problem, 'f_star', None)
    if f_star is not None:
        return float(f_star)
    return None if targets is None else float(np.ravel(targets)[0])

def generations_run(loglist, optimum=None, tol=ConstraintMixin.TARGET_TOL):
    '''The generations a version ran to, read off its runs that did not stop at the target.'''
    full = [len(lg) for lg in loglist
            if optimum is None or 'min' not in lg[-1]
            or float(np.ravel(lg[-1]['min'])[0]) - optimum > tol]
    return max(full) if full else None

class Compare(ReportMixin):

    def __init__(self, config):
        self.__dict__.update(config)

    def _getdata(self):
        '''Load data from the two versions to be compared.'''
        if hasattr(self, 'instance') and 'bbob' in self.problem:
            self.problem += f'-{self.instance}'

        self.basepath = os.path.join(RESULTS_DIR, self.problem)
        path1, path2 = map(
            lambda v: os.path.join(self.basepath, v),
            (self.version1, self.version2)
        )
        self.path2 = path2

        self.v1 = d_.format_version(self.version1)
        self.v2 = d_.format_version(self.version2)
        if self.v1 == self.v2:
            self.v1, self.v2 = self.version1, self.version2

        agg_logs = {
            self.v1: d_.load_pickle(path1, f'log_{self.aggregation_op}.pkl'),
            self.v2: d_.load_pickle(path2, f'log_{self.aggregation_op}.pkl')
        }

        loglists = {
            self.v1: d_.load_pickle(path1, 'log_list.pkl'),
            self.v2: d_.load_pickle(path2, 'log_list.pkl')
        }

        hofs = {
            self.v1: d_.load_pickle(path1, 'hof.pkl'),
            self.v2: d_.load_pickle(path2, 'hof.pkl')
        }

        try:
            with open(os.path.join(path1, 'problem_instance.pkl'), 'rb') as f:
                p1 = pickle.load(f)
            with open(os.path.join(path2, 'problem_instance.pkl'), 'rb') as f:
                p2 = pickle.load(f)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                'Problem instance file not found. '
                "Ensure that 'problem_instance.pkl' is present in the results folder."
            ) from e

        if p1.n_var != p2.n_var:
            raise ValueError(
                f'Cannot compare versions with different number of variables: '
                f'{self.v1} has {p1.n_var}, {self.v2} has {p2.n_var}.'
            )
        self.n_var = p1.n_var
        self.ref_front = ref_front(p1)
        self.targets = None if self.ref_front is None else self.ref_front.min(axis=0)
        self.optimum = single_objective_optimum(p1, self.targets)
        log1, log2 = agg_logs[self.v1], agg_logs[self.v2]
        if 'nevals' in log1[-1] and 'nevals' in log2[-1]:
            b1, b2 = log1[-1]['nevals'], log2[-1]['nevals']
            gen = max((max(np.diff([r['nevals'] for r in lg]), default=0)
                       for lg in (log1, log2)), default=0)
            optimum = self.optimum if self.probtype == 'single' else None
            g1, g2 = (generations_run(loglists[v], optimum) for v in (self.v1, self.v2))
            if abs(b1 - b2) > max(gen, 0.05 * max(b1, b2)):
                if None not in (g1, g2) and g1 != g2:
                    raise ValueError(
                        f'Cannot compare versions with different evaluation budgets: '
                        f'{self.v1} used {b1:.0f}, {self.v2} used {b2:.0f}.'
                    )
                warn(
                    f'Equal generations but different evaluation budgets '
                    f'({self.v1}: {b1:.0f}, {self.v2}: {b2:.0f}): '
                    'the comparison is not evaluation-fair. '
                    "Consider re-running both versions with a 'budget'."
                )
        elif len(log1) != len(log2):
            raise ValueError(
                f'Cannot compare versions with different number of generations: '
                f'{self.v1} has {len(log1)}, {self.v2} has {len(log2)}.'
            )
        self.n_gen = int(log1[-1]['gen']) + 1 if 'gen' in log1[-1] else len(log1)
        self.evaluate = p1.evaluate
        if self.probtype == 'single' and self.optimum is not None:
            self.targets = np.asarray([self.optimum], float)

        if self.probtype == 'multi':
            if not hasattr(self, 'n_obj'):
                raise ValueError("Number of objectives 'n_obj' must be "
                                 'specified for multi-objective problems.')
            if not hasattr(self, 'P'):
                raise ValueError("Reference points parameter 'P' must be "
                                 'specified for multi-objective problems.')
            if self.ref_front is None:
                raise ValueError(
                    f"No reference Pareto front available for '{self.problem}': IGD and "
                    'the hypervolume reference point need one. pymoo downloads the fronts '
                    'of the constrained problems, so this needs network access.'
                )
            try:
                self.ref_points = uniform_reference_points(self.n_obj, self.P)
            except Exception as e:
                raise ValueError(
                    f'Failed to generate reference points for '
                    f'n_obj={self.n_obj} and P={self.P}: {e}'
                ) from e

        return agg_logs, loglists, hofs

    def compare(self):
        '''Perform the comparison between the two versions.'''
        agg_logs, loglists, hofs = self._getdata()

        pha = d_.PostHocAnalysis(
                {self.v1: hofs[self.v1], self.v2: hofs[self.v2]}, 
                probname=self.problem,
                v1=self.v1,
                v2=self.v2,
                ngen=self.n_gen,
                nvar=self.n_var,
                targets=self.targets
        )
        
        if self.probtype == 'single':
            self._report_single(agg_logs, loglists, pha)
        elif self.probtype == 'multi':
            self._report_multi(pha)
        else:
            raise ValueError(f'Unsupported run type: {self.probtype}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
            description='Compare two versions of an optimization problem'
        )
    parser.add_argument('--config', type=str, required=True,
                        help='YAML configuration file for the experiment.')
    parser.add_argument('-i', '--internal', action='store_true',
                        help='Load internal configuration instead of YAML file.')

    args, remaining = parser.parse_known_args()
    if args.internal:
        params = d_.load_internal(args.config, configtype='evalconfig')
        # a BBOB function's results folder carries the instance its own layer ran
        instance = d_.load_internal(args.config).get('instance')
        if instance is not None:
            params.setdefault('instance', instance)
    else:
        params = d_.load_yaml(args.config)

    overrides = d_.parse_extra_args(remaining)
    if overrides:
        d_.apply_overrides(params, overrides)

    Compare(params).compare()