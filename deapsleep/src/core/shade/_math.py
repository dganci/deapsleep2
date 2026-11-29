import numpy as np

def fit(ind) -> float:
    '''Scalar fitness.'''
    return float(np.ravel(ind.fitness.values)[0])

def mean_wl(values, weights, fallback: float = 1.0) -> float:
    '''Weighted Lehmer mean (Tanabe & Fukunaga, 2014).'''
    s = np.asarray(values, float)
    w = np.asarray(weights, float)
    total = w.sum()
    if not np.isfinite(total) or total <= 0.0:
        # every weight zero means every success was an exact tie. The reference
        # divides by that zero, and its guard `fabs(Sum) > 1e-8` is false against
        # the NaN that comes back, so it returns the fallback - which is what this
        # returns rather than re-weighting uniformly and answering something else
        return fallback
    w = w / total
    den = float(np.sum(w * s))
    return float(np.sum(w * s ** 2)) / den if abs(den) > 1e-8 else fallback

def randc(loc: float, scale: float) -> float:
    '''Cauchy sample as in JADE/L-SHADE: resample if <= 0, truncate at 1.'''
    for _ in range(1000):
        v = loc + scale * np.tan(np.pi * (np.random.rand() - 0.5))
        if v > 0:
            return min(v, 1.0)
    return min(max(loc, 1e-6), 1.0)

def as_cdf(probs: np.ndarray) -> np.ndarray:
    '''Returns a cumulative distribution.'''
    cdf = np.cumsum(probs)
    cdf /= cdf[-1]
    return cdf

def pick(cdf: np.ndarray) -> int:
    '''Returns an index from a prepared cumulative distribution.'''
    return int(cdf.searchsorted(np.random.random_sample(), side='right'))

def rank_weights(order: np.ndarray, kp: float, first_index: int = 1) -> np.ndarray:
    '''Rank-based selection probabilities over a fitness ordering, normalised.'''
    n = len(order)
    w = np.empty(n)
    w[order] = np.exp(-kp * np.arange(first_index, n + first_index) / n)
    return w / w.sum()

def remove_worst(items: list, mass: list, n_new: int) -> tuple:
    '''RemoveWorst as L-SRTDE.cpp, RDEx.cpp and rdex_sop.cpp all spell it.'''
    n = len(items)
    items, mass = list(items), list(mass)
    for _ in range(n - n_new):
        # strict >, so the first maximum wins, as the reference's scan does
        worst = int(np.argmax(mass))
        # the shift copies i+1 into i and stops at n-1, so it never reaches the
        # last slot: whoever sits there is found worst again next round and
        # absorbs the remaining removals. The scan range does not narrow either,
        # so it keeps seeing the duplicate the shift leaves behind. This keeps
        # the n_new best only about nine times in ten, and never the better set
        items[worst:n - 1] = items[worst + 1:n]
        mass[worst:n - 1] = mass[worst + 1:n]
    return items[:n_new], mass[:n_new]

