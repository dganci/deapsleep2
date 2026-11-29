import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def cec2017_problem(func_num: int, dim: int):
    from deapsleep.src.problems.cec2017.problem import cec2017
    return cec2017(dim, func_num=func_num)

def population(host: str, dim: int) -> int:
    '''The size this host's own paper prescribes.'''
    from deapsleep.src.core.popsize import popsize
    return popsize(host, dim)

def _minion(name):
    '''One runner per algorithm minionpy carries; same shape.'''
    def run(problem, dim, budget, seed):
        import minionpy as mp

        def f(X, _=None):
            return np.ravel(problem.evaluate(np.atleast_2d(np.asarray(X, float)),
                                             return_values_of=['F'])).tolist()

        bounds = list(zip(np.asarray(problem.xl, float).tolist(),
                          np.asarray(problem.xu, float).tolist()))
        algorithm = getattr(mp, name)
        return float(algorithm(func=f, bounds=bounds, maxevals=budget,
                               seed=seed).optimize().fun)
    return run

def _minionpy_is_installed(host: str) -> None:
    '''Say what is missing.'''
    try:
        import minionpy  # noqa: F401
    except ImportError:
        raise SystemExit(
            f'minionpy is not installed, and it carries the {host} '
            f"authors' own C++. Nothing has been run.\n"
            f"  pip install -e '.[reference]'") from None

def _cma_can_take_bounds():
    '''Prove pycma works with this numpy.'''
    import cma
    try:
        cma.CMAEvolutionStrategy(
            [0.0, 0.0], 0.3, {'bounds': [[-1.0, -1.0], [1.0, 1.0]], 'maxfevals': 4,
                              'popsize': 4, 'seed': 1, 'verbose': -9})
    except Exception as exc:
        import numpy
        raise SystemExit(
            f'pycma {cma.__version__} cannot build a bounded strategy under '
            f'numpy {numpy.__version__}: {type(exc).__name__}: {exc}. '
            f'Nothing has been run.\n  pip install -U "cma>=4.0"') from None

def run_cmaes(problem, dim, budget, seed, popsize=None):
    '''Hansen's pycma, at the population size the campaign uses.'''
    import cma
    lo = np.asarray(problem.xl, float)
    hi = np.asarray(problem.xu, float)
    rng = np.random.default_rng(seed)
    x0 = lo + rng.random(dim) * (hi - lo)
    es = cma.CMAEvolutionStrategy(
        x0.tolist(), 0.3 * float(np.mean(hi - lo)),
        {'bounds': [lo.tolist(), hi.tolist()], 'maxfevals': budget,
         'popsize': popsize or population('cmaes', dim),
         'seed': int(seed) + 1,
         'verbose': -9})
    best = float('inf')
    while not es.stop():
        xs = es.ask()
        vals = np.ravel(problem.evaluate(np.asarray(xs, float),
                                         return_values_of=['F'])).tolist()
        es.tell(xs, vals)
        best = min(best, min(vals))
    return best

DE_OPTIONS = {
    'mutation_strategy': 'rand1bin',
    'mutation_rate': 0.5,
    'crossover_rate': 0.9,
}

def _de_options_are_honoured():
    '''Prove the configuration reaches the optimiser before a reference is built on it.'''
    import minionpy as mp

    def value(options):
        def f(X, _=None):
            return [float(np.sum(np.asarray(x, float) ** 2)) for x in X]
        return float(mp.Differential_Evolution(
            func=f, bounds=[(-5.0, 5.0)] * 5, maxevals=1000, seed=1,
            options=options).optimize().fun)

    default = value(None)
    for key, setting in (('mutation_strategy', DE_OPTIONS['mutation_strategy']),
                         ('population_size', 90)):
        if value({key: setting}) == default:
            raise SystemExit(
                f'minionpy ignored the option {key!r}: same answer as its '
                f'own defaults. Check the option names against the '
                f'installed minionpy.')

def run_de(problem, dim, budget, seed):
    '''DE/rand/1/bin through minionpy's C++, at the campaign's F, CR and population.'''
    import minionpy as mp

    def f(X, _=None):
        return np.ravel(problem.evaluate(np.atleast_2d(np.asarray(X, float)),
                                         return_values_of=['F'])).tolist()

    bounds = list(zip(np.asarray(problem.xl, float).tolist(),
                      np.asarray(problem.xu, float).tolist()))
    options = dict(DE_OPTIONS, population_size=population('de', dim))
    return float(mp.Differential_Evolution(
        func=f, bounds=bounds, maxevals=budget, seed=seed,
        options=options).optimize().fun)

def errors_against(values, f_star: float) -> list[float]:
    '''f(x) - f*, floored at zero.'''
    return [max(0.0, float(v) - float(f_star)) for v in values]