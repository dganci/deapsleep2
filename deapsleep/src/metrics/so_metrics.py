import os
import warnings
import numpy as np
import pandas as pd

EPS_EQ = 1e-4
CEC_ZERO = 1e-8

def scalars(values) -> np.ndarray:
    '''A logbook column as floats, whatever shape each row recorded it in.'''
    return np.asarray([float(np.ravel(v)[0]) for v in values])

def report_constraints(G, H, eps: float = EPS_EQ) -> np.ndarray:
    '''Compute the reported constraint violations for one solution.'''
    g = np.ravel(np.asarray(G, float))
    h = np.abs(np.ravel(np.asarray(H, float)))
    return np.concatenate([
        np.maximum(0.0, g),
        np.where(h - eps > 0.0, h, 0.0)
    ])

def cec_table(bests: dict, optimum: float | None = None,
              violations: dict | None = None,
              constraints: dict | None = None) -> pd.DataFrame:
    '''Build a CEC-style performance table.'''
    rows = {}
    for version, values in bests.items():
        f = np.asarray(values, float)
        viol = None if violations is None else np.asarray(violations[version], float)
        row = {'Runs': f.size}
        if viol is not None:
            row['Feasible (%)'] = 100.0 * float((viol <= 0).mean())
            report_v = viol
            c_all = None
            if constraints is not None:
                c_all = np.abs(np.asarray(constraints[version], float))
                if c_all.ndim > 1 and c_all.shape[1]:
                    report_v = c_all.sum(axis=1) / c_all.shape[1]
            order_by = np.lexsort((f, np.where(viol > 0, report_v, 0.0), viol > 0))
            median_run = order_by[len(order_by) // 2]
            row['v (median run)'] = float(np.ravel(report_v)[median_run])
            if c_all is not None:
                c = c_all[median_run] if c_all.ndim > 1 else c_all
                row['c>1'] = int((c > 1.0).sum())
                row['c>0.01'] = int((c > 0.01).sum())
                row['c>1e-4'] = int((c > 1e-4).sum())
            f = f[viol <= 0]
        if f.size:
            if optimum is None:
                e = f
            else:
                error = f - optimum
                if np.any(error < -CEC_ZERO):
                    worst = float(np.min(error))
                    warnings.warn(f'an error of {worst:.3g} is below the optimum by more '
                         f'than the {CEC_ZERO:g} floor. f* = {optimum:g} is '
                         f'either wrong or not the optimum of what was run; the '
                         f'table below reports those cells as zero.',
                         RuntimeWarning, stacklevel=2)
                e = np.where(error <= CEC_ZERO, 0.0, error)
            row.update(Best=e.min(), Worst=e.max(), Median=float(np.median(e)),
                       Mean=e.mean(), Std=e.std())
        rows[version] = row
    order = ['Best', 'Worst', 'Median', 'Mean', 'Std', 'Runs',
             'Feasible (%)', 'v (median run)', 'c>1', 'c>0.01', 'c>1e-4']
    df = pd.DataFrame.from_dict(rows, orient='index')
    return df[[c for c in order if c in df.columns]]


class SOPerformanceMetrics:
    '''The single-objective metrics: ACR, FTRT, FBP and ERT.'''

    def __init__(self, agg_logs, loglists, stat, **kwargs):
        self.agg_logs = agg_logs
        self.loglists = loglists
        self.stat = stat
        self.target = kwargs.get('target')
        self.max_gen = kwargs.get('max_gen')
        self.thr = kwargs.get('thr')
        self.budget = kwargs.get('budget')
        self._compute_results()

    def _series(self, key: str) -> np.ndarray:
        '''Extract a logbook column as a float array.'''
        return scalars(self.logbook.get(key, []))

    def _cumevals(self) -> np.ndarray:
        '''Cumulative evaluation counts per logged row.'''
        if 'nevals' in self.logbook:
            return np.asarray(self.logbook['nevals'], int)
        return np.cumsum(np.asarray(self.logbook.get('evals', []), int))

    def acr(self):
        '''Average convergence rate.'''
        if self.target is None:
            return None

        values = self._series(self.stat)
        if len(values) < 2:
            warnings.warn('Not enough generations for ACR.')
            return None
        if self.max_gen:
            values = values[: self.max_gen]

        best = np.minimum.accumulate(np.asarray(values, float))
        t = len(best) - 1
        if t < 1:
            return None
        e0 = abs(self.target - best[0])
        et = abs(self.target - best[-1])
        if e0 <= 0.0:
            return 1.0, t
        return float(1.0 - (et / e0) ** (1.0 / t)), t

    def ftrt(self):
        '''Fixed-Target Running Time: first generation where stat <= thr.'''
        if self.thr is None:
            return None

        values = self._series(self.stat)
        mask = values <= self.thr
        if not mask.any():
            return None

        idx = int(np.argmax(mask))
        cumevals = self._cumevals()
        return int(cumevals[idx]), idx

    def fbp(self):
        '''Fixed-Budget Performance: the best value reached within the budget.'''
        if self.budget is None:
            return None

        cumevals = self._cumevals()
        mask = cumevals <= self.budget
        if not mask.any():
            return None

        idx = int(np.where(mask)[0][-1])
        values = self._series(self.stat)
        if idx >= len(values):
            return None
        # the best reached by then, not where the search happened to be standing:
        # the series is one generation's minimum and the non-elitist hosts move
        # away from what they found. acr accumulates for the same reason.
        best = np.minimum.accumulate(np.asarray(values[:idx + 1], float))
        return float(best[-1]), idx

    @staticmethod
    def ert(runs, stat, thr, budget):
        '''Expected Running Time (Auger & Hansen 2005).'''
        if thr is None or budget is None:
            return None

        spent, successes = 0, []
        for run in runs:
            values = scalars(run.get(stat, []))
            cum = (np.asarray(run['nevals'], int) if 'nevals' in run
                   else np.cumsum(np.asarray(run.get('evals', []), int)))
            if not len(cum):
                continue
            mask = values <= thr
            if mask.any():
                hit = int(cum[int(np.argmax(mask))])
                successes.append(hit)
                spent += hit
            else:
                spent += int(cum[-1])

        if not successes:
            return float('inf'), 0
        return int(spent / len(successes)), len(successes)

    def _compute_results(self):
        '''For each version in agg_logs.'''
        records = {}

        for label, log in self.agg_logs.items():
            self.logbook = pd.DataFrame(log) if not isinstance(log, pd.DataFrame) else log.copy()
            record = {}

            acr_res = self.acr()
            if acr_res:
                acr_val, acr_gen = acr_res
                record[f'ACR (target={self.target})'] = (
                    f'Value={acr_val:.2e}, Gen={acr_gen}')

            ftrt_res = self.ftrt()
            if ftrt_res:
                fevals, fgen = ftrt_res
                record[f'FTRT ({self.stat}≤{self.thr})'] = f'Evals={fevals}, Gen={fgen}'

            fbp_res = self.fbp()
            if fbp_res:
                fbp_val, fbp_gen = fbp_res
                record[f'FBP (budget={self.budget})'] = (
                    f'Value={fbp_val:.2e}, Gen={fbp_gen}')
            elif self.budget is not None:
                warnings.warn(f'No logged generation fits in the budget for {label}.')

            runs = [pd.DataFrame(r) if not isinstance(r, pd.DataFrame) else r
                    for r in self.loglists.get(label, [])]
            ert_res = self.ert(runs, self.stat, self.thr, self.budget)
            if ert_res:
                ert_evals, ert_succ = ert_res
                record[f'ERT(thr={self.thr}, bud={self.budget})'] = (
                    f'Evals={ert_evals}, Succ={ert_succ}')

            records[label] = record

        self.df = pd.DataFrame.from_dict(records, orient='index')

    def save_csv(self, path: str, filename: str):
        '''Save metrics table (transposed) to CSV.'''
        self.df.T.to_csv(os.path.join(path, filename))

    def save_markdown(self, path: str, filename: str):
        '''Save metrics table (transposed) in Markdown format.'''
        with open(os.path.join(path, filename), 'w') as f:
            f.write(self.df.T.to_markdown(tablefmt='grid'))
