import contextlib
import io
import pathlib
import random
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def front_of(job):
    '''The front one run of one layer leaves behind.'''
    from campaign.reference.multi import problem_of
    from deapsleep.src.core import EVOLVERS, Initializer
    from utils.utils import load_internal

    layer, budget, seed = job
    config = load_internal(f'multi.{layer}')
    ev = dict(config['base']['evolparams'])
    ip = dict(config['base']['initparams'])
    np.random.seed(seed)
    random.seed(seed)

    problem, _ = problem_of(layer)
    attrs = [['attr_float', random.uniform, lo, hi]
             for lo, hi in zip(problem.xl, problem.xu)]
    ip.update(ind_type=list, pop_type=list)
    ev.update(problem=problem, budget=budget, ngen=10 ** 9, save_pop=False,
              statparams={'min': np.min}, cec_checkpoints=False)
    ev.pop('algorithm', None)
    evolver = EVOLVERS['ga'](Initializer(*attrs, **ip).toolbox, **ev)
    with contextlib.redirect_stdout(io.StringIO()):
        _, archive = evolver.moo()
    return np.array([ind.fitness.values for ind in archive], float)

def fronts_of(layer, budget, seeds, jobs=1):
    '''Every run of one layer, the same shape the single-objective check uses.'''
    from campaign.workers import mapped

    tasks = [(layer, int(budget), int(s)) for s in seeds]
    return mapped(front_of, tasks, jobs)
