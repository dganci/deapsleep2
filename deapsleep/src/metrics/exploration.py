import numpy as np

def dimension_wise_diversity(population) -> float:
    '''Div of Cheng et al. (2014): over the variables, the mean distance of the individuals from their median.'''
    X = np.asarray([list(ind) for ind in population], float)
    return float(np.mean(np.abs(X - np.median(X, axis=0))))

def xpl_xpt(diversity) -> tuple[np.ndarray, np.ndarray]:
    '''XPL% and XPT% of Morales-Castañeda et al. (2020), from the diversity of one run.'''
    div = np.asarray(diversity, float)
    xpl = 100.0 * div / div.max()
    return xpl, np.abs(div - div.max()) / div.max() * 100.0
