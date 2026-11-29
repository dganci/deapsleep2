from app.fields.shared import (
    PROBLEM_NAME, PROBLEM_TYPE,
    VERSION_FIELD,
)

opt_FIELDS = [
    PROBLEM_NAME,
    PROBLEM_TYPE,
    VERSION_FIELD,
    {
        'label': 'Algorithm:',
        'key': 'algorithm',
        'tooltip': (
            "Accepted: 'ga' (default), 'de', 'lshade', 'nlshade-rsp',\n"
            "'lsrtde', 'rdex', 'rde26', 'cmaes'. Only 'ga' is\n"
            'multi-objective.\n'
            'Every one but the GA ignores the crossover, mutation,\n'
            'selection and replacement fields: it has its own.'
        ),
    },
    {
        'label': 'Dropout mechanisms (space separated):',
        'key': 'mechanisms',
        'tooltip': (
            "Accepted: 'idrop', 'pdrop', 'pexempt', 'm1', 'm2'.\n"
            "Combine them: 'pdrop idrop' is I&PDrop1, 'pexempt idrop'\n"
            "I&PDrop2, 'pdrop pexempt idrop' I&PDrop3.\n"
            'm1 and m2 are the decoupled ones, for the ablation.'
        ),
    },
    {
        'label': 'Constraint handling:',
        'key': 'constraints',
        'tooltip': (
            "Accepted: 'deb' (default), 'eps', 'grad', 'grad-init',\n"
            "'penalty'. Only meaningful on a constrained problem."
        ),
    },
    {
        'label': 'Number of runs*',
        'key': 'n_runs',
        'tooltip': '',
    },
    {
        'label': 'Number of generations*',
        'key': 'ngen',
        'tooltip': '',
    },
    {
        'label': 'Number of variables:',
        'key': 'n_var',
        'tooltip': ('Leave empty on the problems whose dimension is fixed\n'
                    '(the g-suite, BNH, OSY, TNK, the knapsack ...).'),
    },
    {
        'label': 'Evaluation budget:',
        'key': 'budget',
        'tooltip': (
            'Maximum number of fitness evaluations.\n'
            'When set, runs stop on budget exhaustion and the number of\n'
            'generations is ignored (fair comparisons across versions).'
        ),
    },
    {
        'label': 'Individual dropout rate(s):',
        'key': 'indD_rate',
        'tooltip': 'Accepted: float or list of floats in [0, 1] (e.g., 0.3 for 30% dropout).',
    },
    {
        'label': 'Population dropout rate(s):',
        'key': 'popD_rate',
        'tooltip': 'Accepted: float or list of floats in [0, 1] (e.g., 0.3 for 30% dropout).',
    },
]