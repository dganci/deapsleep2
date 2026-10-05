import numpy as np
from pymoo.core.problem import Problem

EPS_EQ = 1e-4

def _round(x):
    '''MATLAB's round, which breaks ties away from zero.'''
    return np.sign(x) * np.floor(np.abs(x) + 0.5)

class _RW(Problem):
    '''Common shape: box bounds, inequalities as g(x) <= 0, equalities as h(x) = 0.'''

    RC: int = 0
    FBEST: float = 0.0

    def __init__(self, xl, xu, n_ieq_constr, n_eq_constr=0):
        super().__init__(n_var=len(xl), n_obj=1, n_ieq_constr=n_ieq_constr,
                         n_eq_constr=n_eq_constr, xl=np.asarray(xl, float),
                         xu=np.asarray(xu, float), vtype=float)

    @staticmethod
    def _x(X):
        return np.atleast_2d(np.asarray(X, float)).copy()