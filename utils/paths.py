import os

ROOT = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__), 
            '..'
            )
        )

CONFIG_DIR = os.path.join(
    ROOT, 
    'deapsleep', 
    'experiments', 
    'configurations'
)

RESULTS_DIR = os.environ.get(
    'DEAPSLEEP_RESULTS',
    os.path.join(
        ROOT,
        'results'
    )
)

def tables_dir():
    '''Path to check tables'''
    import pathlib as _p
    return _p.Path(os.environ.get(
        'DEAPSLEEP_TABLES', os.path.join(ROOT, 'campaign', 'tables'))).expanduser()

def figures_dir():
    '''Path to check figures'''
    import pathlib as _p
    return _p.Path(os.environ.get(
        'DEAPSLEEP_FIGURES', os.path.join(ROOT, 'campaign', 'figures'))).expanduser()