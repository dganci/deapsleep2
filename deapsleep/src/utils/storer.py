import os
import pickle
import numpy as np
import pandas as pd
from collections import defaultdict
from collections.abc import Iterable
from deap.tools import Logbook
from .visualizer import Visualizer
from utils.paths import RESULTS_DIR

CEC2017_CHECKPOINTS = (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4,
                       0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CEC2024_CHECKPOINTS = tuple(k / 1000 for k in range(1, 1001))
CEC2006_CHECKPOINTS = (0.01, 0.1, 1.0)
CEC2017C_CHECKPOINTS = (0.1, 0.5, 1.0)
CEC2026_CHECKPOINTS = tuple(k / 2000 for k in range(1, 2001))

class Storer(Visualizer):
    '''Extend Visualizer to store multiple runs.'''
    
    def __init__(self, problem: str, version: str):
        super().__init__(problem, version)
        self.path = os.path.join(RESULTS_DIR, problem, version)
        self.loglist = []
        self.paretos = []
        self.evolres = {'best': [], 'evals': []}
        self.statres = defaultdict(list)
        self.lastats = defaultdict(list)
        self.feasres = defaultdict(list)

    def add_log(self, log: Logbook):
        '''Append a run's Logbook.'''
        self.loglist.append(log)

    def add_evolution(self, log: Logbook, archive: Iterable):
        '''Record.'''
        self.evolres['best'].append(archive)
        cumulative = log.select('nevals') if 'nevals' in log.header else []
        self.evolres['evals'].append(int(cumulative[-1]) if len(cumulative)
                                     else int(sum(log.select('evals'))))

    def add_stats(self, log: Logbook, keys: Iterable[str]):
        '''For each stat key, save the entire series (statres) and the last value (lastats).'''
        for k in keys:
            series = log.select(k)
            self.statres[k].append(series)
            self.lastats[k].append(series[-1])

    def add_feasibility(self, archive: Iterable, constrained: bool = True):
        '''Per-run feasibility of the reported best.'''
        best = next(iter(archive), None)
        if not constrained or best is None or not hasattr(best, 'violation'):
            return
        self.feasres['violation'].append(float(best.violation))
        self.feasres['feasible'].append(float(best.violation) <= 0.0)
        self.feasres['f_raw'].append(
            float(np.ravel(getattr(best, 'f_raw', best.fitness.values))[0]))

    def add_pareto(self, archive: Iterable):
        '''Store the final Pareto front as a list of fitness tuples.'''
        self.paretos.append([tuple(ind.fitness.values) for ind in archive])

    def _align(self, key: str = 'nevals', checkpoints=None, budget=None):
        '''Resample every run on a common grid of cumulative evaluations.'''
        starts = [lb[0][key] for lb in self.loglist]
        ends = [lb[-1][key] for lb in self.loglist]
        if checkpoints:
            budget = budget or max(ends)
            grid = np.array([f * budget for f in checkpoints if f * budget >= max(starts)])
            if grid.size == 0:
                grid = np.array([max(ends)], float)
        else:
            n_rows = max(len(lb) for lb in self.loglist)
            grid = np.linspace(max(starts), max(ends), n_rows)

        aligned = []
        for lb in self.loglist:
            evals = np.asarray(lb.select(key))
            res = Logbook()
            res.header = lb.header
            for b in grid:
                idx = max(int(np.searchsorted(evals, b, side='right')) - 1, 0)
                row = dict(lb[idx])
                row[key] = int(b)
                res.record(**row)
            aligned.append(res)
        return aligned

    def _aggregate(self, op: str, align_on: str | None = None, fmt: str = '{:.2e} \u00B1 {:.2e}',
                   checkpoints=None, budget=None):
        '''Aggregate logbooks across runs using 'op' ('mean' or 'median').'''
        header = self.loglist[0].header

        if align_on is None and len({len(lb) for lb in self.loglist}) > 1:
            align_on = 'nevals'
        if align_on is not None:
            if align_on not in header:
                raise ValueError(f"Cannot align runs: '{align_on}' is not logged.")
            loglist = self._align(align_on, checkpoints, budget)
            index = pd.Index(loglist[0].select(align_on), name='Evaluations')
            if 'gen' in header:
                self.budget_map = pd.DataFrame(
                    {f'run{r}': lb.select('gen') for r, lb in enumerate(loglist)},
                    index=index
                )
                self.budget_map[op] = getattr(np, op)(self.budget_map.to_numpy(), axis=1)
        else:
            loglist = self.loglist
            index = pd.Index(range(len(loglist[0])), name='Generation')

        num_log = Logbook()
        num_log.header = header  # type: ignore
        fmt_rows = []

        for i in range(len(loglist[0])):
            row_center = {}
            row_fmt = {}
            for key in header:
                vals = np.array([lb[i][key] for lb in loglist], dtype=object)
                arr = np.stack(vals) if isinstance(vals[0], Iterable) else vals[:, None]
                if arr.dtype == object:
                    try:
                        arr = arr.astype(float)
                    except (TypeError, ValueError):
                        pass

                center = getattr(np, op)(arr, axis=0)
                disp = np.std(arr, axis=0) if op == 'mean' else np.median(np.abs(arr - center),
                    axis=0)

                row_center[key] = center.item() if center.size == 1 else center.tolist()
                texts = [fmt.format(c, d) for c, d in zip(center.flatten(), disp.flatten())]
                row_fmt[key] = '; '.join(texts)

            num_log.record(**row_center)
            fmt_rows.append(row_fmt)

        self.num_agg = num_log
        self.fmt_agg = pd.DataFrame(fmt_rows, index=index)

    def save(self, op: str = 'median', align_on: str | None = None, checkpoints=None,
             budget=None):
        '''Create output directory and save.'''
        os.makedirs(self.path, exist_ok=True)
        if not self.loglist:
            raise ValueError('No logbooks to save.')

        with open(os.path.join(self.path, 'log_list.pkl'), 'wb') as f:
            pickle.dump(self.loglist, f)

        self._aggregate(op, align_on=align_on, checkpoints=checkpoints, budget=budget)
        with open(os.path.join(self.path, f'log_{op}.pkl'), 'wb') as f:
            pickle.dump(self.num_agg, f)
        if getattr(self, 'budget_map', None) is not None:
            self.saveCSV(self.budget_map, 'budget_gen_map', index_name='Evaluations')

        with open(os.path.join(self.path, 'hof.pkl'), 'wb') as f:
            pickle.dump(self.evolres, f)

        if self.feasres['feasible']:
            self.saveCSV(dict(self.feasres), 'feasibility', index_name='Run')