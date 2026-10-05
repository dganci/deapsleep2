import contextlib
import io
import pathlib
import random
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from campaign.make_reference import tasks_per_worker  # noqa: E402
from campaign.workers import mapped  # noqa: E402

def error_of(job):
    '''The error f(x) - f* of one run floored at 1e-8.'''
    from deapsleep.src.core import EVOLVERS, Initializer, popsize
    from deapsleep.src.problems.cec2017.problem import cec2017
    from utils.utils import load_internal

    host, func_num, dim, budget, seed = job
    config = load_internal('single.cec2017', algorithm=host)
    ev = dict(config['base']['evolparams'])
    ip = dict(config['base']['initparams'])
    np.random.seed(seed)
    random.seed(seed)
    problem = cec2017(dim, func_num=func_num)
    attrs = [['attr_float', random.uniform, lo, hi]
             for lo, hi in zip(problem.xl, problem.xu)]
    ip['pop_size'] = popsize(host, dim)
    ip.update(ind_type=list, pop_type=list)
    ev.update(problem=problem, hof=1, budget=budget, ngen=10 ** 9, save_pop=False,
              statparams={'min': np.min}, cec_checkpoints=False)
    evolver = EVOLVERS[host](Initializer(*attrs, **ip).toolbox, **ev)
    with contextlib.redirect_stdout(io.StringIO()):
        _, hof = evolver.soo()
    error = float(np.ravel(hof[0].fitness.values)[0]) - float(problem.f_star)
    return 0.0 if error <= 1e-8 else error

def errors_of(host, func_num, dim, budget, seeds, jobs=1):
    '''Every run of one cell, in worker processes that are replaced as they fill up.'''
    tasks = [(host, func_num, dim, budget, int(s)) for s in seeds]
    return mapped(error_of, tasks, jobs, tasks_per_worker(budget, dim))
