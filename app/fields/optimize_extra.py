from app.fields.shared import (
    AGGREGATION_OP,
)

opt_EXTRA_FIELDS = [
    {
        'label': 'Population size',
        'key': 'pop_size',
        'default': '200',
        'tooltip': None
    },
    {
        'label': 'Hall of Fame (n. of top solutions to save)',
        'key': 'hof',
        'default': '20',
        'tooltip': 'Has to be <= population size.'
    },
    {
        'label': 'Crossover operator',
        'key': 'mate',
        'default': 'cxOnePoint',
        'tooltip': (
            "Chance that two individuals will be mated.\n"
            "Accepted: DEAP crossover operators (e.g., 'cxOnePoint',\n"
            "'cxTwoPoint', 'cxUniform', 'cxSimulatedBinaryBounded', etc.).\n"
            "For 'cxSimulatedBinaryBounded', add 'eta_cx' (float ~5-20; "
            'lower → offspring more diverse from parents).'
        )
    },
    {
        'label': 'Crossover probability',
        'key': 'cxpb',
        'default': '0.75',
        'tooltip': 'Accepted: float in [0, 1].'
    },
    {
        'label': 'Mutation operator',
        'key': 'mutate',
        'default': 'mutGaussian',
        'tooltip': (
            "Accepted: DEAP mutation operators (e.g., 'mutFlipBit',\n"
            "'mutPolynomialBounded', 'mutGaussian', 'mutShuffleIndexes').\n"
            "For 'mutPolynomialBounded', add 'eta_mut' (float ~5-20; "
            'lower → offspring more diverse from parents).'
        )
    },
    {
        'label': 'Mutation probability',
        'key': 'mutpb',
        'default': '0.1',
        'tooltip': "Chance that an individual is mutated.\nAccepted: float in [0, 1]."
    },
    {
        'label': 'Individual probability',
        'key': 'indpb',
        'default': '0.75',
        'tooltip': ('Chance that each gene of a mutated individual is changed.\n'
                    'Accepted: float in [0, 1].')
    },
    {
        'label': 'Selection operator',
        'key': 'select',
        'default': 'selTournament',
        'tooltip': ("Accepted: DEAP selection operators (e.g., 'selTournament',\n"
                    "'selBest', 'selWorst', 'selRoulette', 'selRandom',\n"
                    "'selNSGA2').")
    },
    {
        'label': 'Replacement operator',
        'key': 'replacement_operator',
        'default': 'mu_plus_lambda',
        'tooltip': ("Accepted: 'elitism', 'generational', 'mu_plus_lambda',\n"
                    "'mu_plus_lambda_nsga2', 'mu_comma_lambda',\n"
                    "'steady_state', 'random_replacement'.\n"
                    'Ignored by every host but the GA: theirs is intrinsic.')
    },
    {
        'label': 'DE differential weight (F)',
        'key': 'F',
        'default': None,
        'tooltip': ("Only for algorithm 'de'. Accepted: float, typically in\n"
                    '[0.4, 1.0] (default 0.5).')
    },
    {
        'label': 'DE crossover rate (CR)',
        'key': 'CR',
        'default': None,
        'tooltip': "Only for algorithm 'de'. Accepted: float in [0, 1] (default 0.9)."
    },
    AGGREGATION_OP,
    {
        'label': 'Seed',
        'key': 'seed',
        'default': '42',
        'tooltip': 'Accepted: any integer.'
    },
    {
        'label': 'Save full population history (True or False)',
        'key': 'save_pop',
        'default': 'False',
        'tooltip': "Accepted: 'True' or 'False'."
    }
]