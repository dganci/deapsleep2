# Reference points used by NSGA-III for niche selection (affecting population size)
# Based on Deb & Jain, 2014 (IEEE TEC 18(4); the early access is dated 2013)

import numpy as np
from math import comb
from deap.tools import uniform_reference_points

#: Most points lie on simplex boundary if obj > 7
#: then, add a second layer shifted towards the center
SINGLE_LAYER_MAX_OBJ = 7

#: ref * scaling + (1 - scaling) / M
INNER_SCALING = 0.5

# 1 value: 1 layer
# 2 values: outer and inner layer
TABLE_I = {3: (12,), 5: (6,), 8: (3, 2), 10: (3, 2), 15: (2, 1)}

def count(n_obj: int, p: int) -> int:
    '''The number of Das-Dennis points, H = C(M + p - 1, p) for M objectives.'''
    return comb(n_obj + p - 1, p)

def divisions_for(n_obj: int, target: int) -> int:
    '''Largest number of divisions whose reference points fit the target population.'''
    if n_obj < 2:
        # count(1, p) is C(p, p) = 1;
        # increasing p would never terminate the search.
        raise ValueError(
            f'NSGA-III niches against a lattice on the simplex of the '
            f'objectives, and {n_obj} objective has no simplex. Use a '
            f'multi-objective problem, or one of the single-objective '
            f'replacement operators.')
    if target < n_obj:
        raise ValueError(
            f'a population of {target} cannot carry a reference point per '
            f'objective on {n_obj} objectives')
    p = 1
    while count(n_obj, p + 1) <= target:
        p += 1
    return p

def popsize(n_obj: int, p: int) -> int:
    '''Smallest multiple of four that is not less than H.'''
    return -(-count(n_obj, p) // 4) * 4

def points(n_obj: int, p: int) -> np.ndarray:
    '''Das-Dennis reference points for one layer.'''
    if n_obj < 2:
        raise ValueError(
            f'{n_obj} objective has no simplex to place reference points on.')
    return np.asarray(uniform_reference_points(n_obj, p), dtype=float)

def layered_points(n_obj: int, outer: int, inner: int) -> np.ndarray:
    '''An outer boundary layer and a scaled inner layer.'''
    return np.vstack([
        points(n_obj, outer),
        np.asarray(uniform_reference_points(n_obj, inner, scaling=INNER_SCALING), dtype=float)
        ])

def layered_count(n_obj: int, outer: int, inner: int) -> int:
    '''Total number of reference points in both layers.'''
    return count(n_obj, outer) + count(n_obj, inner)

def layers_for(n_obj: int, target: int) -> tuple:
    '''Two layers whose total number of points is closest to the target.'''
    best = None
    for outer in range(1, target + 2):
        if count(n_obj, outer) > target:
            break
        for inner in range(1, outer + 1):
            total = layered_count(n_obj, outer, inner)
            if total > target:
                break
            if best is None or (total, outer) > (best[0], best[1]):
                best = (total, outer, inner)
    if best is None:
        raise ValueError(
            f'no two-layer lattice on {n_obj} objectives fits in {target} points')
    return best[1], best[2]

def lattice(n_obj: int, target: int) -> np.ndarray:
    '''The reference points NSGA-III uses for niche selection.'''
    if n_obj <= SINGLE_LAYER_MAX_OBJ:
        return points(n_obj, divisions_for(n_obj, target))
    return layered_points(n_obj, *layers_for(n_obj, target))

def tabulated_count(n_obj: int) -> int:
    '''Number of reference points Table I specifies for this n_obj.'''
    divs = TABLE_I[n_obj]
    return count(n_obj, divs[0]) if len(divs) == 1 else layered_count(n_obj, *divs)

def population_for(n_obj: int) -> int:
    '''Population size Table I specifies for this n_obj.'''
    return -(-tabulated_count(n_obj) // 4) * 4
