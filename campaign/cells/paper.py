# The re-evaluation of Ganci & Correia (2026): their problems, sizes, population,
# generations and seeds, their five methods, run by their GA and by a GA set up as
# the literature sets one up, each under their budget of generations and under an
# equal budget of evaluations.

from itertools import product

from .phases import LAYERS

import yaml

PAPER_SINGLE = ('ackley', 'griewank', 'rastrigin', 'schwefel', 'rosenbrock',
                'bbob-f2', 'bbob-f10', 'bbob-f16', 'bbob-f17', 'bbob-f21', 'bbob-f23',
                'bbob-f24')
#: The paper's functions whose optimum is the origin, again with it moved away.
SHIFTED = ('ackley_shifted', 'griewank_shifted', 'rastrigin_shifted')
PAPER_MULTI = ('zdt1', 'zdt2', 'zdt3', 'zdt4', 'zdt6')
PAPER_DIMS = (10, 40)
POP, GENERATIONS, RUNS, SEED = 200, 1000, 30, 42

#: The extremes of the paper's rate grid, {0.25, 0.50, 0.75}.
LEVELS = (0.25, 0.75)

#: Table 1 of the paper, and the settings the literature gives each kind of problem:
#: a real-coded GA with SBX and polynomial mutation, and NSGA-II as Deb et al. (2002).
#: {indpb} is 1/n, filled in per size.
CONFIGS = {
    'paper': {
        'single': '--mate=cxOnePoint --cxpb=0.75 --mutate=mutGaussian --sigma=0.5 '
                  '--mutpb=0.1 --indpb=0.75 --select=selTournament --tournsize=2 '
                  '--replacement_operator=mu_plus_lambda',
        'multi': '--mate=cxSimulatedBinaryBounded --eta_cx=15 --cxpb=0.75 '
                 '--mutate=mutPolynomialBounded --eta_mut=15 --mutpb=0.1 --indpb=0.75 '
                 '--select=selNSGA2 --replacement_operator=mu_plus_lambda_nsga2'},
    'standard': {
        'single': '--mate=cxSimulatedBinaryBounded --eta_cx=20 --cxpb=0.9 '
                  '--mutate=mutPolynomialBounded --eta_mut=20 --mutpb=1.0 --indpb={indpb} '
                  '--select=selTournament --tournsize=2 --replacement_operator=mu_plus_lambda',
        'multi': '--mate=cxSimulatedBinaryBounded --eta_cx=20 --cxpb=0.9 '
                 '--mutate=mutPolynomialBounded --eta_mut=20 --mutpb=1.0 --indpb={indpb} '
                 '--select=selCrowdedTournament --replacement_operator=mu_plus_lambda_nsga2'},
}

#: The budget column and the flag of each protocol: the paper's 1000 generations after
#: the first (--ngen counts the first), or the evaluations those would cost if every
#: offspring were evaluated, whatever a method spends per generation.
PROTOCOLS = {'gens': (0, f'--ngen={GENERATIONS + 1}'),
             'fes': (POP * (GENERATIONS + 1), '')}

def variants():
    '''Every method at the extremes of the paper's rates, named by them, and the elitist PDrops.'''
    def tag(k, r):
        return f'{k}{int(r * 100)}'
    yield 'base', '', ''
    for ri in LEVELS:
        yield f'idrop-{tag("i", ri)}', 'idrop', f'--indD_rate={ri}'
    for rp in LEVELS:
        yield f'pdrop-{tag("p", rp)}', 'pdrop', f'--popD_rate={rp}'
    for ri, rp in product(LEVELS, LEVELS):
        yield (f'ipdrop1-{tag("i", ri)}-{tag("p", rp)}', 'pdrop,idrop',
               f'--indD_rate={ri} --popD_rate={rp}')
    for ri, re in product(LEVELS, LEVELS):
        yield (f'ipdrop2-{tag("i", ri)}-{tag("e", re)}', 'pexempt,idrop',
               f'--indD_rate={ri} --p_exempt={re}')
    # the exemption is drawn among the individuals PDrop kept, so any pair of rates holds
    for ri, rp, re in product(LEVELS, LEVELS, LEVELS):
        yield (f'ipdrop3-{tag("i", ri)}-{tag("p", rp)}-{tag("e", re)}',
               'pdrop,pexempt,idrop',
               f'--indD_rate={ri} --popD_rate={rp} --p_exempt={re}')
    for name, mech in (('pdrop', 'pdrop'), ('ipdrop1', 'pdrop,idrop'),
                       ('ipdrop3', 'pdrop,pexempt,idrop')):
        yield f'{name}-e', mech, '--popD_strg=3'

def folder_of(kind: str, prob: str) -> str:
    '''Where a problem's results land: a BBOB function's folder carries its instance.'''
    instance = yaml.safe_load((LAYERS / 'problems' / kind / f'{prob}.yaml').read_text()).get(
        'instance')
    return f'{prob}-{instance}' if instance is not None else prob

def paper_rows(config: str, protocol: str) -> dict:
    '''The run cells and their comparisons, under one configuration and one protocol.'''
    budget, flag = PROTOCOLS[protocol]
    cells, pairs = [], []
    for kind, probs in (('single', PAPER_SINGLE + SHIFTED), ('multi', PAPER_MULTI)):
        for prob, D in product(probs, PAPER_DIMS):
            folder = folder_of(kind, prob)
            settings = CONFIGS[config][kind].format(indpb=round(1 / D, 6))
            for name, mech, rates in variants():
                version = f'ga_{name}_D{D}'
                cells.append(dict(
                    phase='paper', problem=f'{kind}.{prob}', folder=folder,
                    version=version, host='ga', mech=mech, run=RUNS, budget=budget,
                    seed=SEED,
                    extra=' '.join(s for s in (
                        f'--n_var={D} --pop_size={POP} --save_pop=False', settings,
                        flag, rates) if s)))
                if name != 'base':
                    pairs.append(dict(
                        phase='comparisons', problem=f'{kind}.{prob}', folder=folder,
                        version=version, host='ga', mech=f'ga_base_D{D}', run=1,
                        budget=0, seed=SEED,
                        extra=f'--n_obj={2 if kind == "multi" else 1}'))
    return {'paper': cells, 'comparisons': pairs}
