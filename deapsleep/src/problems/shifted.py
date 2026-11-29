import numpy as np
from pymoo.core.problem import Problem
from pymoo.problems import get_problem

#: The shift is drawn from this share of each variable's box, so the optimum stays inside it.
SHARE = 0.8

class Shifted(Problem):
    '''A pymoo function with its optimum moved off the origin: f(x - o), o fixed per size.'''

    def __init__(self, base: str, n_var: int, seed: int = 0):
        self.inner = get_problem(base, n_var=n_var)
        super().__init__(n_var=n_var, n_obj=1, xl=self.inner.xl, xu=self.inner.xu)
        rng = np.random.default_rng(seed)
        self.shift = rng.uniform(SHARE * np.asarray(self.inner.xl, float),
                                 SHARE * np.asarray(self.inner.xu, float))
        self.f_star = float(np.ravel(self.inner.evaluate(np.zeros(n_var)))[0])

    def _evaluate(self, x, out, *args, **kwargs):
        out['F'] = self.inner.evaluate(np.atleast_2d(x) - self.shift)

def shifted(n_var=None, base='rastrigin', seed=0):
    '''The configuration layer's entry point: the named pymoo function, shifted.'''
    return Shifted(base, int(n_var), seed)
