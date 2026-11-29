import numpy as np
from scipy.stats import wilcoxon as _wilcoxon

LOWER_IS_BETTER = {'Hypervolume': False}

def wilcoxon(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    # run i of either cell starts from the instance's seed + i, so when one ran
    # more - a bound baseline's 51 against a rate cell's 30 - the first n are the pairs
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    if a.size < 2 or np.allclose(a, b):
        return 0.0, 1.0
    # zero_method='zsplit', coherently with campaign/collect.py
    return _wilcoxon(a, b, zero_method='zsplit')


def a12(a, b):
    '''Vargha-Delaney A12: the chance a draw from b beats one from a, ties counting half.'''
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return float('nan')
    d = np.asarray(b)[None, :] - np.asarray(a)[:, None]
    return float((np.sum(d > 0) + 0.5 * np.sum(d == 0)) / (a.size * b.size))
