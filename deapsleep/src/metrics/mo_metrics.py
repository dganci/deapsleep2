import os
import warnings
import numpy as np
import pandas as pd
from math import sqrt
try:
    from scipy.spatial.distance import cdist
    _scipy_available = True
except ImportError:
    _scipy_available = False
try:
    from moocore import hypervolume as _hv_backend
    from moocore import hv_approx as _hv_approx
except ImportError:
    _hv_approx = None
    try:
        from deap.tools._hypervolume import hv as _hv
        _hv_backend = _hv.hypervolume
    except ImportError:
        _hv_backend = None

#: Past five objectives the exact hypervolume of a front of thousands is out of
#: reach - 575 s for 120 points at ten - and it is estimated instead, by Monte
#: Carlo with a fixed seed: a relative error of 1e-4 to 6e-4, measured against
#: the exact value where that could still be had.
EXACT_HV_MAX_OBJ = 5
HV_SAMPLES = 1_000_000

def hypervolume_backend_works() -> bool:
    '''Check whether a hypervolume backend is available and usable.'''
    if _hv_backend is None:
        return False
    try:
        value = float(
            _hv_backend(
                np.array([[0.5, 0.5], [0.2, 0.8]]),
                np.array([1.0, 1.0])
            )
        )
    except Exception:
        return False
    return np.isfinite(value) and value > 0

def diversity(front, extremes):
    '''Compute the NSGA-II diversity (spread) metric.'''
    first_ext, last_ext = extremes
    front = np.atleast_2d(np.asarray(front, float))
    front = front[np.argsort(front[:, 0], kind='stable')]
    df = float(np.linalg.norm(front[0] - np.ravel(first_ext)))
    dl = float(np.linalg.norm(front[-1] - np.ravel(last_ext)))

    if front.shape[0] < 2:
        return df + dl

    distances = [float(np.linalg.norm(a - b)) for a, b in zip(front[:-1], front[1:])]
    mean_d = np.mean(distances)
    deviation = sum(abs(d - mean_d) for d in distances)

    return (df + dl + deviation) / (df + dl + len(distances) * mean_d)

def convergence(front, optimal):
    '''Average nearest Euclidean distance from the observed front to the optimal one.'''
    dists = []
    for p in front:
        sq = np.sum((optimal - p) ** 2, axis=1)
        dists.append(sqrt(np.min(sq)))
    return float(np.mean(dists))

def hypervolume(front, ref_point=None, ref_front=None):
    '''Compute the hypervolume (HV) of a front.'''
    if _hv_backend is None:
        raise ImportError('No hypervolume backend: pip install moocore.')
    arr = np.asarray(front, float)
    if ref_point is None:
        base = np.asarray(ref_front, float) if ref_front is not None else arr
        nadir = np.max(base, axis=0)
        span = nadir - np.min(base, axis=0)
        ref_point = nadir + 0.1 * np.where(span > 0, span, 1.0)
    ref_point = np.asarray(ref_point, float)
    arr = arr[np.all(arr < ref_point, axis=1)]
    if arr.size == 0:
        return 0.0
    if arr.shape[1] > EXACT_HV_MAX_OBJ and _hv_approx is not None:
        return float(_hv_approx(arr, ref=ref_point, nsamples=HV_SAMPLES, seed=0))
    return float(_hv_backend(arr, ref_point))

def igd(obtained, optimal):
    '''Compute the Inverted Generational Distance (IGD).'''
    if not _scipy_available:
        raise ImportError('IGD requires scipy.spatial.distance.cdist.')
    A = np.asarray(obtained)
    Z = np.asarray(optimal)
    dist_matrix = cdist(A, Z)
    return float(np.mean(np.min(dist_matrix, axis=0)))

METRICS = ('Diversity', 'Convergence', 'Hypervolume', 'IGD')

class MOPerformanceMetrics:
    '''Compute and store multi-objective performance metrics.'''
    def __init__(self, fronts, ref_front, ref_points=None, feasible=None):
        if not hypervolume_backend_works():
            raise ImportError(
                'the hypervolume backend is unusable here. Install moocore '
                '(pip install moocore), or check that deap still ships '
                'tools._hypervolume. Refusing to report a column of NaN.')
        self.fronts = fronts
        self.ref_front = np.asarray(ref_front, float)
        self.ref_points = ref_points
        self.feasible = feasible or {}
        nadir = np.max(self.ref_front, axis=0)
        span = nadir - np.min(self.ref_front, axis=0)
        self._hv_ref = nadir + 0.1 * np.where(span > 0, span, 1.0)
        self._compute_results()

    def _one_run(self, front, version, run):
        '''Every metric of one run.'''
        out = {}
        front = np.asarray(front, float)
        order = np.argsort(self.ref_front[:, 0], kind='stable')
        ends = (self.ref_front[order[0]], self.ref_front[order[-1]])
        how = {
            'Diversity': lambda f: diversity(f, ends),
            'Convergence': lambda f: convergence(f, self.ref_front),
            'Hypervolume': lambda f: hypervolume(f, ref_point=self._hv_ref),
            'IGD': lambda f: igd(f, self.ref_front),
        }
        for name in METRICS:
            if front.ndim != 2 or front.shape[0] == 0:
                out[name] = np.nan
                continue
            try:
                out[name] = float(how[name](front))
            except Exception as e:
                warnings.warn(f'{name} failed for {version}_{run}: {e}')
                out[name] = np.nan
        return out

    def _compute_results(self):
        '''Compute metrics for all versions and runs.'''
        records = {}
        self.all_metrics = {}

        for version, runs in self.fronts.items():
            metrics = {m: [] for m in METRICS}
            feasible = list(self.feasible.get(version, [True] * len(runs)))
            feasible += [True] * (len(runs) - len(feasible))

            for run, front in enumerate(runs):
                if not feasible[run]:
                    for m in METRICS:
                        metrics[m].append(np.nan)
                    continue
                values = self._one_run(front, version, run)
                for m in METRICS:
                    metrics[m].append(values[m])

            self.all_metrics[version] = metrics

            rec = {'Runs': len(runs),
                   'Feasible (%)': (100.0 * float(np.mean(feasible[:len(runs)]))
                                    if len(runs) else np.nan)}
            for m, vals in metrics.items():
                arr = np.asarray(vals, float)

                if arr.size == 0 or np.all(np.isnan(arr)):
                    rec[m] = np.nan
                    rec[f'{m}_q1'] = np.nan
                    rec[f'{m}_q3'] = np.nan
                    continue

                rec[m] = float(np.nanmedian(arr))
                rec[f'{m}_q1'] = float(np.nanpercentile(arr[~np.isnan(arr)], 25))
                rec[f'{m}_q3'] = float(np.nanpercentile(arr[~np.isnan(arr)], 75))

            records[version] = rec

        self.df = pd.DataFrame.from_dict(records, orient='index')
        self.df.index.name = 'Version'

    def get_distributions(self, version: str):
        '''Return the full distributions of metrics for a given version.'''
        distribs = {}
        for m in METRICS:
            try:
                distribs[m] = self.all_metrics[version][m]
            except KeyError:
                distribs[m] = []
        return distribs

    def save_csv(self, path: str, filename: str):
        '''Save the aggregated metrics (mean e std) per version to CSV.'''
        full_path = os.path.join(path, filename)
        self.df.to_csv(full_path, index=True)

    def save_markdown(self, path: str, filename: str):
        '''Save the aggregated metrics (mean e std) per version in Markdown.'''
        full_path = os.path.join(path, filename)
        markdown = self.df.to_markdown(tablefmt='grid', index=True)
        with open(full_path, 'w') as f:
            f.write(markdown)

