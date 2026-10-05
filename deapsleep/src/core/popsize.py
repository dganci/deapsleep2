import numpy as np

POPSIZE = { # according to each host's original paper
    'lshade':      lambda D: int(round(18 * D)),
    'nlshade-rsp': lambda D: 30 * D,
    'lsrtde':      lambda D: 20 * D,
    'rdex':        lambda D: 18 * D,
    'rde26':       lambda D: int(round(14.5 * D)),
    'de':          lambda D: int(round(18 * D)),
    'cmaes':       lambda D: 4 + int(np.floor(3 * np.log(D))),
    'ga':          lambda D: 100
}

def popsize(host: str, dim: int) -> int:
    '''Prescribed population size (offspring count for CMA-ES).'''
    try:
        return POPSIZE[host](dim)
    except KeyError:
        raise KeyError(f'No prescribed population size for host {host!r}.') from None