from app.fields.shared import (
    AGGREGATION_OP, PROBLEM_NAME, PROBLEM_TYPE,
    VERSION_TIP,
)

comp_FIELDS = [
    PROBLEM_NAME,
    PROBLEM_TYPE,
    {
        'label': '1st experiment name (e.g., "baseline")*',
        'key': 'version1',
        'tooltip': VERSION_TIP
    },
    {
        'label': '2nd experiment name (e.g., "IDrop")*',
        'key': 'version2',
        'tooltip': VERSION_TIP
    }
]

comp_EXTRA_FIELDS = [
    AGGREGATION_OP,
    {
        'label': 'N. of objectives (for reference set)',
        'key': 'n_obj',
        'default': '1',
        'tooltip': 'Specify the number of objectives (e.g., 1 for single-objective).'
    },
    {
        'label': 'N. of divisions (for reference set)',
        'key': 'P',
        'default': '12',
        'tooltip': (
            'Choose the integer P such that:\n'
            ' C(P + n.obj - 1, n.obj - 1) \u2248 population size.\n\n'
            '    - For 2 objectives: P\u224899\u2192100, 199\u2192200, '
            '499\u2192500, 999\u21921000\n'
            '(Population size \u2248 P+1)\n\n'
            '    - For 3 objectives: P\u224813\u2192105, 19\u2192210, '
            '23\u2192300, 30\u2192496, 43\u2192990\n'
            '(Population size \u2248 (P+2)*(P+1)/2)')
    },
    {
        'label': 'Save full comparison results (True or False)',
        'key': 'save_full',
        'default': 'False',
        'tooltip': "Accepted: 'True' or 'False'."
    }
]