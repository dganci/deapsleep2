import os
import pickle
from functools import partial
import numpy as np
from utils.paths import RESULTS_DIR

def load_pickle(basepath: str, filename: str):
    '''Load a pickle file from basepath/filename.'''
    with open(os.path.join(basepath, filename), 'rb') as f:
        return pickle.load(f)

STAT_FUNCTIONS = {
    'min': np.min, 'max': np.max, 'mean': np.mean, 'std': np.std,
    'med': np.median, 'q1': partial(np.percentile, q=25),
    'q3': partial(np.percentile, q=75),
}

def ref_front(problem):
    '''The analytical Pareto front of 'problem'.'''
    try:
        front = problem.pareto_front()
    except Exception: # probably n_obj > 3
        try:
            from deapsleep.src.core.refpoints import lattice
            n_obj = int(getattr(problem, 'n_obj', 0))
            if n_obj < 2:
                return None
            front = problem.pareto_front(ref_dirs=lattice(n_obj, 250))
        except Exception:
            return None
    return None if front is None else np.asarray(front, float)

def load_logbooks(probname, version, hof='hof.pkl', log_list='log_list.pkl',
    log_agg='log_median.pkl'):
    '''Load stored logbooks from results/'''
    folder = os.path.join(probname.replace('.', os.sep), version)
    hof_path = os.path.join(
        RESULTS_DIR,
        folder, 
        hof
    )
    log_list_path = os.path.join(
        RESULTS_DIR,
        folder,
        log_list
    )
    log_agg_path = os.path.join(
        RESULTS_DIR,
        folder,
        log_agg
    )

    if not os.path.exists(hof_path):
        raise FileNotFoundError(f"Can't find a Hall of Fame for: {probname}")
    if not os.path.exists(log_list_path):
        raise FileNotFoundError(f"Can't find a list of logbooks for: {probname}")
    if not os.path.exists(log_agg_path):
        raise FileNotFoundError(f"Can't find an aggregated logbook for: {probname}")

    return hof_path, log_list_path, log_agg_path

def get_distrib(loglist, stat, target):
    '''Extract a list of fitness values at "target" index from each logbook.'''
    return [logbook.select(stat)[target].item() for logbook in loglist]