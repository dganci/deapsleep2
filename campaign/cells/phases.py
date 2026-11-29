import pathlib

import yaml

from .design import (
    ABLATION, ABLATION_FUNCS, ABLATION_HOSTS, ADDITIVE, CEC2017, CEC_BUDGET, CEC_DIMS,
    CONSTRAINED_EXTRA, CONSTRAINED_SUITES, ESTIMATOR_CONSTRAINED,
    ESTIMATOR_FUNCS, ESTIMATOR_MULTI, ESTIMATORS, HOST, METHODS,
    MULTI, NOT_ADDITIVE, RATE_HOSTS,
    RATES, rw_budget,
)

LAYERS = pathlib.Path(__file__).resolve().parents[2] / 'deapsleep/experiments/configurations'

def mo_budget(prob: str) -> int:
    '''The evaluations of a layer's protocol: its population, for ngen generations and the first.'''
    base = yaml.safe_load((LAYERS / 'problems/multi' / f'{prob}.yaml').read_text())['base']
    return base['initparams']['pop_size'] * (base['evolparams']['ngen'] + 1)

def rows_bound(dims=CEC_DIMS):
    '''CEC2017: 29 functions x 2 dimensions x 8 hosts x 6 methods = 2784 cells.'''
    for D, fes in ((D, CEC_BUDGET[D]) for D in dims):
        for f in CEC2017:
            for host in HOST:
                for name, mech in METHODS.items():
                    yield dict(
                        phase='bound', problem='single.cec2017',
                        version=f'{host}_{name}_F{f}_D{D}', folder='cec2017',
                        run=51, budget=fes, host=host, mech=mech,
                        extra=f'--func_num={f} --n_var={D} '
                              f'--cec_checkpoints=True {NOT_ADDITIVE}')

def rows_constrained():
    '''Three suites, each answering a different question and each under its own published.'''
    for probs, runs, fes, grid, extra in CONSTRAINED_SUITES:
        for prob in probs:
            for host in HOST:
                for name, mech in METHODS.items():
                    yield dict(
                        phase='constrained', problem=f'single.{prob}',
                        version=f'{host}_{name}', folder=prob,
                        run=runs, budget=fes or rw_budget(prob), host=host, mech=mech,
                        extra=f'{CONSTRAINED_EXTRA} --cec_checkpoints={grid}{extra}')

def rows_multi():
    '''Multi-objective: 35 problems x 6 methods = 210 cells, on the GA alone.'''
    for prob in MULTI:
        for name, mech in METHODS.items():
            yield dict(
                phase='multi', problem=f'multi.{prob}',
                version=f'ga_{name}', folder=prob,
                run=30, budget=mo_budget(prob), host='ga', mech=mech,
                extra=CONSTRAINED_EXTRA)

def rows_ablation(dims=CEC_DIMS):
    '''The 2^3 factorial design plus its two coupled cells.'''
    for D, fes in ((D, CEC_BUDGET[D]) for D in dims):
        for f in ABLATION_FUNCS:
            for host in ABLATION_HOSTS:
                for name, mech in ABLATION.items():
                    yield dict(
                        phase='ablation', problem='single.cec2017',
                        version=f'{host}_{name}_F{f}_D{D}', folder='cec2017',
                        run=30, budget=fes, host=host, mech=mech,
                        extra=f'--func_num={f} --n_var={D} --cec_checkpoints=True '
                              f'--indD_strg=expectation --indD_ipw=false')

def rows_rates(dims=CEC_DIMS):
    '''The rates (0.25, 0.50, 0.75) plus the annealed schedule.'''
    for D, fes in ((D, CEC_BUDGET[D]) for D in dims):
        for f in ABLATION_FUNCS:
            for host in RATE_HOSTS:
                for r, tag in RATES.items():
                    yield dict(
                        phase='rates', problem='single.cec2017',
                        version=f'{host}_idrop_r{tag}_F{f}_D{D}', folder='cec2017',
                        run=30, budget=fes, host=host, mech='idrop',
                        extra=f'--func_num={f} --n_var={D} --cec_checkpoints=True '
                              f'--indD_strg=expectation --indD_ipw=false '
                              f'--indD_rate={r} --half_life=0.2')

def rows_estimator(dims=CEC_DIMS):
    '''What the correction is worth, where it is entitled to be used and where it is not.'''
    # the additive problems first, each with its baseline: the first lines of
    # the phase are then a self-contained slice, which the guide runs locally
    for D, fes in ((10, 100_000), (30, 300_000)):
        for prob in ADDITIVE:
            for host in ('ga', 'lshade'):
                yield dict(phase='estimator', problem=f'single.{prob}',
                           version=f'{host}_base_D{D}', folder=prob,
                           run=51, budget=fes, host=host, mech='',
                           extra=f'--n_var={D} --cec_checkpoints=True')
                for tag, flags in ESTIMATORS.items():
                    yield dict(phase='estimator', problem=f'single.{prob}',
                               version=f'{host}_idrop-{tag}_D{D}', folder=prob,
                               run=51, budget=fes, host=host, mech='idrop',
                               extra=f'--n_var={D} --cec_checkpoints=True {flags}')

    for D, fes in ((D, CEC_BUDGET[D]) for D in dims):
        for f in ESTIMATOR_FUNCS:
            for host in ('ga', 'lshade'):
                # no baseline here: the bound phase already runs
                # <host>_base_F<f>_D<D> on this function at this budget, and the
                # seed is per (folder, function, dimension), so it is the same
                # run and the comparison against it is paired
                for tag, flags in ESTIMATORS.items():
                    yield dict(phase='estimator', problem='single.cec2017',
                               version=f'{host}_idrop-{tag}_F{f}_D{D}',
                               folder='cec2017', run=51, budget=fes, host=host,
                               mech='idrop',
                               extra=f'--func_num={f} --n_var={D} '
                                     f'--cec_checkpoints=True {flags}')

    # under constraints and under more than one objective, on the problems whose
    # variable boxes contain the 0/1 filler. No baselines again: the constrained
    # and multi phases already run <host>_base on these, at these budgets
    for probs, runs, fes, grid, extra in CONSTRAINED_SUITES:
        for prob in (p for p in probs if p in ESTIMATOR_CONSTRAINED):
            for host in ('ga', 'lshade'):
                for tag, flags in ESTIMATORS.items():
                    yield dict(phase='estimator', problem=f'single.{prob}',
                               version=f'{host}_idrop-{tag}', folder=prob,
                               run=runs, budget=fes or rw_budget(prob), host=host,
                               mech='idrop',
                               extra=f'{flags} --cec_checkpoints={grid}{extra}')

    for prob in ESTIMATOR_MULTI:
        for tag, flags in ESTIMATORS.items():
            yield dict(phase='estimator', problem=f'multi.{prob}',
                       version=f'ga_idrop-{tag}', folder=prob,
                       run=30, budget=mo_budget(prob), host='ga', mech='idrop',
                       extra=flags)

BOUND_DIMS = CEC_DIMS

def rows_reference():
    '''The baselines alone, at the one dimension (50) the bound phase does not run.'''
    for D, fes in ((50, 500_000),):
        if D in BOUND_DIMS:
            raise ValueError(
                f'the reference phase exists for the dimension the bound phase '
                f'does not run, and D = {D} is now in BOUND_DIMS: the two would '
                f'write the same cells.')
        for f in CEC2017:
            for host in HOST:
                yield dict(phase='reference', problem='single.cec2017',
                           version=f'{host}_base_F{f}_D{D}', folder='cec2017',
                           run=51, budget=fes, host=host, mech='',
                           extra=f'--func_num={f} --n_var={D} --cec_checkpoints=True')