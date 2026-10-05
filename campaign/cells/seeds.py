# one seed per problem instance

import re

SEED_BASE = 1000
SEED_STRIDE = 1000

_seeds: dict[tuple, int] = {}

def instance_key(folder: str, extra: str = '') -> tuple:
    '''What makes two cells the same problem instance: folder, function, size.'''
    func = re.search(r'--func_num=(\d+)', extra or '')
    dim = re.search(r'--n_var=(\d+)', extra or '')
    return (folder, func.group(1) if func else '', dim.group(1) if dim else '')

def register_seeds(rows) -> dict:
    '''Assign every instance its seed, in sorted order, before a single row is written.'''
    keys = sorted({instance_key(r['folder'], r.get('extra', '')) for r in rows})
    _seeds.clear()
    _seeds.update({k: SEED_BASE + SEED_STRIDE * i for i, k in enumerate(keys)})
    return dict(_seeds)

def seed_for(folder: str, extra: str = '') -> int:
    '''The base seed of a problem instance.'''
    key = instance_key(folder, extra)
    if key not in _seeds:
        _seeds[key] = SEED_BASE + SEED_STRIDE * len(_seeds)
    return _seeds[key]