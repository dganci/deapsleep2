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

CEC2017 = [f for f in range(1, 31) if f != 2]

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