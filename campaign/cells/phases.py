from .design import (
    ABLATION, ABLATION_FUNCS, ABLATION_HOSTS, ADDITIVE, CEC2017, CEC2017C,
    CONSTRAINED_EXTRA, ESTIMATORS, GSUITE, HOST, METHODS, MULTI, RATE_HOSTS,
    RATES,
    RWCEC2020,
)

def rows_bound():
    '''CEC2017: 29 functions x 2 dimensions x 6 hosts x 6 methods = 2088 cells.'''
    for D, fes in ((10, 100_000), (30, 300_000)):
        for f in CEC2017:
            for host in HOST:
                for name, mech in METHODS.items():
                    yield dict(
                        phase='bound', problem='single.cec2017',
                        version=f'{host}_{name}_F{f}_D{D}', folder='cec2017',
                        run=51, budget=fes, host=host, mech=mech,
                        extra=f'--func_num={f} --n_var={D} --cec_checkpoints=True '
                              f'--indD_strg=expectation --indD_ipw=false')

def rows_constrained():
    '''Three suites, each answering a different question and each under its own published.'''
    suites = ((CEC2017C, 25, 600_000, 'cec2017c', ' --n_var=30'),
              (GSUITE, 25, 500_000, 'cec2006', ''),
              (RWCEC2020, 25, 100_000, 'cec2017c', ''))
    for probs, runs, fes, grid, extra in suites:
        for prob in probs:
            for host in HOST:
                for name, mech in METHODS.items():
                    yield dict(
                        phase='constrained', problem=f'single.{prob}',
                        version=f'{host}_{name}', folder=prob,
                        run=runs, budget=fes, host=host, mech=mech,
                        extra=f'{CONSTRAINED_EXTRA} --cec_checkpoints={grid}{extra}')

def rows_multi():
    '''Multi-objective: 35 problems x 6 methods = 210 cells, on the GA alone.'''
    for prob in MULTI:
        for name, mech in METHODS.items():
            yield dict(
                phase='multi', problem=f'multi.{prob}',
                version=f'ga_{name}', folder=prob,
                run=30, budget=100_000, host='ga', mech=mech,
                extra=CONSTRAINED_EXTRA)

def rows_ablation():
    '''The 2^3 factorial design plus its two coupled cells.'''
    for D, fes in ((10, 100_000), (30, 300_000)):
        for f in ABLATION_FUNCS:
            for host in ABLATION_HOSTS:
                for name, mech in ABLATION.items():
                    yield dict(
                        phase='ablation', problem='single.cec2017',
                        version=f'{host}_{name}_F{f}_D{D}', folder='cec2017',
                        run=30, budget=fes, host=host, mech=mech,
                        extra=f'--func_num={f} --n_var={D} --cec_checkpoints=True '
                              f'--indD_strg=expectation --indD_ipw=false')

def rows_rates():
    '''The rates (0.25, 0.50, 0.75) plus the annealed schedule.'''
    for D, fes in ((10, 100_000), (30, 300_000)):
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

def rows_estimator():
    '''What the Horvitz-Thompson correction is worth, where it is entitled to be used at all.'''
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

BOUND_DIMS = (10, 30)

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