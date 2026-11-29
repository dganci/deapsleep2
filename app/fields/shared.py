from pathlib import Path
from utils.paths import CONFIG_DIR

def _names(kind: str) -> str:
    '''The problems that actually have a layer, so the hint cannot go stale.'''
    d = Path(CONFIG_DIR) / 'problems' / kind
    return ', '.join(sorted(f.stem for f in d.glob('*.yaml')
                            if not f.stem.endswith('.eval')))

PROBLEM_TIP = (f'Single-objective:\n{_names("single")}\n\n'
               f'Multi-objective:\n{_names("multi")}')

VERSION_TIP = ('Any label. Those of the paper (base, idrop, pdrop,\n'
               'i&pdrop1-3) get their own colour in the comparison figures.')

PROBLEM_NAME = {
    'label': 'Problem name*',
    'key': 'problem_name',
    'tooltip': PROBLEM_TIP,
}

PROBLEM_TYPE = {
    'label': 'Problem type (single or multi)*',
    'key': 'problem_type',
    'tooltip': "Accepted: 'single', 'multi'.",
}

VERSION_FIELD = {
    'label': 'Experiment name (e.g. "baseline")*',
    'key': 'version',
    'tooltip': VERSION_TIP,
}

AGGREGATION_OP = {
    'label': 'Logbook aggregation operator (mean or median)',
    'key': 'aggregation_op',
    'default': 'median',
    'tooltip': "Accepted: 'mean' or 'median'."
}