import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def problem_of(layer: str):
    '''The pymoo problem a multi-objective layer names.'''
    from deapsleep.src.tester import _build_problem
    from utils.utils import load_internal

    cfg = load_internal(f'multi.{layer}')
    built = _build_problem(cfg['problem'], cfg.get('n_var'),
                           cfg.get('additional') or {}, None,
                           cfg['base']['evolparams'])
    problem = built[0] if isinstance(built, tuple) else built
    return problem, int(cfg['base']['initparams']['pop_size'])

def operators_of(layer: str):
    '''The variation this layer uses.'''

    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM

    from utils.utils import load_internal

    evol = load_internal(f'multi.{layer}')['base']['evolparams']

    crossover = SBX(eta=float(evol.get('eta_cx', 15)),
                    prob=float(evol.get('cxpb', 0.9)), # per-mating probability
                    prob_exch=0.5) # chance of exchanging the two values a mating produces
    mutation = PM(eta=float(evol.get('eta_mut', 20)),
                  prob=float(evol.get('mutpb', 0.9)))
    return crossover, mutation

def _pymoo(name: str):
    '''NSGA-II and NSGA-III w/ pymoo.'''
    def run(problem, budget: int, seed: int, pop_size: int, operators=None):
        from pymoo.optimize import minimize

        crossover, mutation = operators if operators else (None, None)
        extra = ({'crossover': crossover, 'mutation': mutation}
                 if operators else {})
        if name == 'nsga2':
            from pymoo.algorithms.moo.nsga2 import NSGA2

            algorithm = NSGA2(pop_size=pop_size, **extra)
        else:
            from pymoo.algorithms.moo.nsga3 import NSGA3

            from deapsleep.src.core.refpoints import lattice
            algorithm = NSGA3(ref_dirs=lattice(int(problem.n_obj), pop_size),
                              pop_size=pop_size, **extra)
        found = minimize(problem, algorithm, ('n_evals', int(budget)),
                         seed=int(seed), verbose=False)
        return np.atleast_2d(np.asarray(found.F, float))
    return run

RUNNERS = {
    'nsga2': (_pymoo('nsga2'),
              'NSGA-II: Deb, Pratap, Agarwal & Meyarivan (2002), through pymoo',
              "a third party's implementation"),
    'nsga3': (_pymoo('nsga3'),
              'NSGA-III: Deb & Jain (2014), through pymoo',
              "a third party's implementation"),
}

INDICATORS = ('IGD', 'Hypervolume')

def indicators_of(front: np.ndarray, problem) -> dict:
    '''Both indicators of one front, against that problem's analytical one.'''
    from deapsleep.src.metrics.mo_metrics import hypervolume, igd
    from utils.utils import ref_front

    truth = ref_front(problem)
    if truth is None:
        raise ValueError(
            f'{type(problem).__name__} has no analytical front, so neither '
            f'indicator can be computed and there is nothing to compare against.')
    front = np.asarray(front, float)
    return {'IGD': float(igd(front, truth)),
            'Hypervolume': float(hypervolume(front, ref_front=truth))}