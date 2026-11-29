from .design import (
    ABLATION, ABLATION_FUNCS, ABLATION_HOSTS, ADDITIVE, CEC2017, CEC2017C, CEC_DIMS,
    ESTIMATOR_CONSTRAINED, ESTIMATOR_FUNCS, ESTIMATOR_MULTI, ESTIMATORS,
    GSUITE, HOST, METHODS, MULTI, N_OBJ,
    RATE_HOSTS, RATE_TAGS,
    RWCEC2020,
)

def rows_comparisons(dims=CEC_DIMS):
    '''Every comparison the campaign needs, one pair per line.'''
    for D in dims:
        for f in CEC2017:
            for host in HOST:
                for name in METHODS:
                    if name == 'base':
                        continue
                    yield dict(phase='comparisons', problem='single.cec2017',
                               folder='cec2017', version=f'{host}_{name}_F{f}_D{D}',
                               host=host, mech=f'{host}_base_F{f}_D{D}',
                               run=1, budget=0, extra='--n_obj=1')
    for prob in CEC2017C + GSUITE + RWCEC2020:
        for host in HOST:
            for name in METHODS:
                if name == 'base':
                    continue
                yield dict(phase='comparisons', problem=f'single.{prob}',
                           folder=prob, version=f'{host}_{name}',
                           host=host, mech=f'{host}_base',
                           run=1, budget=0, extra='--n_obj=1')
    for prob in MULTI:
        for name in METHODS:
            if name == 'base':
                continue
            yield dict(phase='comparisons', problem=f'multi.{prob}',
                       folder=prob, version=f'ga_{name}',
                       host='ga', mech='ga_base',
                       run=1, budget=0, extra=f'--n_obj={N_OBJ[prob]}')

    for D in dims:
        for f in ABLATION_FUNCS:
            for host in ABLATION_HOSTS:
                for name in ABLATION:
                    if name in ('abl-000', 'abl-110c', 'abl-111c'):
                        continue
                    yield dict(phase='comparisons', problem='single.cec2017',
                               folder='cec2017', version=f'{host}_{name}_F{f}_D{D}',
                               host=host, mech=f'{host}_abl-000_F{f}_D{D}',
                               run=1, budget=0, extra='--n_obj=1')
                for coupled, decoupled in (('abl-110c', 'abl-110'),
                                           ('abl-111c', 'abl-111')):
                    yield dict(phase='comparisons', problem='single.cec2017',
                               folder='cec2017',
                               version=f'{host}_{coupled}_F{f}_D{D}',
                               host=host, mech=f'{host}_{decoupled}_F{f}_D{D}',
                               run=1, budget=0, extra='--n_obj=1')

    for D in (10, 30):
        for prob in ADDITIVE:
            for host in ('ga', 'lshade'):
                for tag in ESTIMATORS:
                    yield dict(phase='comparisons', problem=f'single.{prob}',
                               folder=prob, version=f'{host}_idrop-{tag}_D{D}',
                               host=host, mech=f'{host}_base_D{D}',
                               run=1, budget=0, extra='--n_obj=1')

    for D in dims:
        for f in ESTIMATOR_FUNCS:
            for host in ('ga', 'lshade'):
                for tag in ESTIMATORS:
                    yield dict(phase='comparisons', problem='single.cec2017',
                               folder='cec2017',
                               version=f'{host}_idrop-{tag}_F{f}_D{D}',
                               host=host, mech=f'{host}_base_F{f}_D{D}',
                               run=1, budget=0, extra='--n_obj=1')

    for prob in ESTIMATOR_CONSTRAINED:
        for host in ('ga', 'lshade'):
            for tag in ESTIMATORS:
                yield dict(phase='comparisons', problem=f'single.{prob}',
                           folder=prob, version=f'{host}_idrop-{tag}',
                           host=host, mech=f'{host}_base',
                           run=1, budget=0, extra='--n_obj=1')

    for prob in ESTIMATOR_MULTI:
        for tag in ESTIMATORS:
            yield dict(phase='comparisons', problem=f'multi.{prob}',
                       folder=prob, version=f'ga_idrop-{tag}',
                       host='ga', mech='ga_base',
                       run=1, budget=0, extra=f'--n_obj={N_OBJ[prob]}')

    for D in dims:
        for f in ABLATION_FUNCS:
            for host in RATE_HOSTS:
                for tag in RATE_TAGS:
                    yield dict(phase='comparisons', problem='single.cec2017',
                               folder='cec2017',
                               version=f'{host}_idrop_r{tag}_F{f}_D{D}',
                               host=host, mech=f'{host}_base_F{f}_D{D}',
                               run=1, budget=0, extra='--n_obj=1')