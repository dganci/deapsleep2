from app.fields.shared import (
    PROBLEM_TIP, VERSION_FIELD,
)

plot_FIELDS = [
    {
        'label': 'Problem name*',
        'key': 'problem',
        'tooltip': PROBLEM_TIP,
    },
    VERSION_FIELD,
    {
        'label': 'Logbook aggregation operator (mean or median)*',
        'key': 'op',
        'default': 'median',
        'tooltip': (
            "Accepted: 'mean' or 'median'."
        )
    },
        {
        'label': 'Flag for exploration vs exploitation plot (True or False)*',
        'key': 'xpl_xpt',
        'default': 'False',
        'tooltip': (
            "Accepted: 'True' or 'False'."
        )
    },
    {
        'label': 'Evolution plot x-axis (auto, evals or gens)*',
        'key': 'xaxis',
        'default': 'auto',
        'tooltip': (
            "Accepted: 'auto', 'evals' or 'gens'.\n"
            "'auto' uses evaluations for budget-based results, generations otherwise."
        )
    }
]