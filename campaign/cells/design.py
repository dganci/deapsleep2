METHODS = {
    'base': '',
    'idrop': 'idrop',
    'pdrop': 'pdrop',
    'ipdrop1': 'pdrop,idrop',
    'ipdrop2': 'pexempt,idrop',
    'ipdrop3': 'pdrop,pexempt,idrop',
}

ABLATION = {
    'abl-000': '', 'abl-100': 'm1', 'abl-010': 'm2', 'abl-001': 'pdrop',
    'abl-110': 'm1,m2', 'abl-101': 'm1,pdrop', 'abl-011': 'm2,pdrop',
    'abl-111': 'm1,m2,pdrop',
    'abl-110c': 'idrop', 'abl-111c': 'pdrop,idrop',
}

HOST = ['ga', 'de', 'lshade', 'nlshade-rsp', 'lsrtde', 'rdex', 'rde26', 'cmaes']

ABLATION_FUNCS = (1, 4, 7, 11, 15, 21, 25, 30)

ABLATION_HOSTS = ('ga', 'lshade', 'lsrtde')

RATE_HOSTS = ('lshade', 'lsrtde')

RATES = {'0.25': '025', '0.5': '05', '0.75': '075', '[0.75,0.05]': 'ann'}

RATE_TAGS = tuple(RATES.values())

NOT_ADDITIVE = '--indD_strg=expectation --indD_ipw=false'

CONSTRAINED_EXTRA = NOT_ADDITIVE

ADDITIVE = ('sphere', 'rastrigin', 'schwefel')

ESTIMATORS = {
    'sub-ipw': '--indD_strg=substitute --indD_ipw=true',
    'sub-raw': '--indD_strg=substitute --indD_ipw=false',
    'exp-raw': NOT_ADDITIVE,
}

#: Where the correction is asked for on a landscape it was not built for: one
#: function from each CEC2017 class - unimodal, simple multimodal, hybrid,
#: composition - against the same three estimators the additive problems get.
ESTIMATOR_FUNCS = (1, 5, 15, 25)

CEC2017 = [f for f in range(1, 31) if f != 2]

#: The protocol's MaxFES, 10000 x D, at every size the CEC2017 data is published for.
CEC_BUDGET = {10: 100_000, 30: 300_000, 50: 500_000, 100: 1_000_000}

#: The sizes the CEC2017 phases run at, unless make_manifest.py --cec-dims says otherwise.
CEC_DIMS = (10, 30)

#: The GA's PDrop methods again, with a restoration that keeps the best of the
#: held-out, the offspring and the parents instead of all of the first two.
ELITIST = ('pdrop', 'ipdrop1', 'ipdrop3')
ELITIST_FLAG = '--popD_strg=3'

GSUITE = [f'g{i}' for i in range(1, 25)]

CEC2017C = [f'c{i:02d}' for i in range(1, 29)]

RWCEC2020 = ['rw_speed_reducer', 'rw_refrigeration', 'rw_spring',
             'rw_pressure_vessel', 'rw_welded_beam', 'rw_three_bar_truss',
             'rw_clutch_brake', 'rw_gear_train_planetary', 'rw_step_cone_pulley',
             'rw_thrust_bearing', 'rw_rolling_bearing', 'rw_gas_transmission',
             'rw_helical_spring', 'rw_gear_train', 'rw_himmelblau']

MANY_OBJ = {'dtlz1_m5': 5, 'dtlz2_m5': 5, 'dtlz1_m8': 8, 'dtlz2_m8': 8,
            'dtlz2_m10': 10}

MULTI = ['zdt1', 'zdt2', 'zdt3', 'zdt4', 'zdt6',
         'dtlz1', 'dtlz2', 'dtlz3', 'dtlz4', 'dtlz7',
         'bnh', 'srn', 'tnk', 'osy', 'ctp1', 'welded_beam',
         *[f'mw{i}' for i in range(1, 15)],
         *MANY_OBJ]

N_OBJ = {p: MANY_OBJ.get(
    p, 3 if p.startswith('dtlz') or p in ('mw4', 'mw8', 'mw14') else 2)
    for p in MULTI}

#: The three constrained suites, each with its own run count, budget and
#: checkpoint grid. Read by the phase that runs them and by the estimator arm
#: that borrows a problem from each, so the two cannot drift apart.
CONSTRAINED_SUITES = ((CEC2017C, 25, 600_000, 'cec2017c', ' --n_var=30'),
                      (GSUITE, 25, 500_000, 'cec2006', ''),
                      (RWCEC2020, 25, None, 'cec2017c', ''))

#: The size of each real-world problem, which its budget is read from.
RW_SIZE = {'rw_speed_reducer': 7, 'rw_refrigeration': 14, 'rw_spring': 3,
           'rw_pressure_vessel': 4, 'rw_welded_beam': 4, 'rw_three_bar_truss': 2,
           'rw_clutch_brake': 5, 'rw_gear_train_planetary': 9, 'rw_step_cone_pulley': 5,
           'rw_thrust_bearing': 4, 'rw_rolling_bearing': 10, 'rw_gas_transmission': 4,
           'rw_helical_spring': 3, 'rw_gear_train': 4, 'rw_himmelblau': 5}

def rw_budget(prob: str) -> int:
    '''Kumar et al. (2020): MaxFEs by the problem's size.'''
    D = RW_SIZE[prob]
    return next(fes for cap, fes in ((10, 100_000), (30, 200_000), (50, 400_000),
                                     (150, 800_000), (float('inf'), 1_000_000))
                if D <= cap)

#: Where the correction is asked for under constraints and under more than one
#: objective. The 0/1 filler is only a substitution where it is inside the
#: variable's box, and on 25 of the 67 constrained problems and 3 of the 35
#: multi-objective ones it is not; and at two variables IDrop drops nothing,
#: since it always keeps two. These are one problem per suite past both, plus
#: dtlz7, whose objectives are additive, and dtlz2, whose are not.
ESTIMATOR_CONSTRAINED = ('c01', 'g1', 'rw_step_cone_pulley')

ESTIMATOR_MULTI = ('dtlz2', 'dtlz7')

#: IDrop with the paper's estimator, `substitute` with the Horvitz-Thompson
#: correction, beside the campaign's `expectation`, as <method>-ht. Not where the
#: 0/1 filler is outside a variable's box, which on the multi-objective problems
#: IDrop runs on is osy and welded_beam.
HT_FLAGS = '--indD_strg=substitute --indD_ipw=true'
HT_METHODS = ('idrop', 'ipdrop1', 'ipdrop2', 'ipdrop3')
OUTSIDE_THE_BOX = ('osy', 'welded_beam')

#: Problems whose size is fixed at two variables, with that size. IDrop always
#: keeps two, so it drops nothing from them and a cell of it there would be its
#: baseline: the manifest does not write those, and skipped.txt names them.
NOTHING_TO_DROP = {'g6': 2, 'g8': 2, 'g11': 2, 'g24': 2, 'rw_three_bar_truss': 2,
                   'bnh': 2, 'ctp1': 2, 'srn': 2, 'tnk': 2}