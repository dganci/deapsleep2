import ctypes
import numpy as np
from pymoo.core.problem import Problem
from .._suite import NativeProblem
from ._lib import HERE, load, lock
from ._data import VALID_D, data_available, optimum

class CEC2017(NativeProblem, Problem):
    '''evaluate() returns the raw f(x) with the internal bias.'''

    STATE, RESET, HERE = 'cec17_state', 'cec17_reset', HERE

    def __init__(self, func_num: int, n_var: int = 30):
        self._validate(func_num, n_var)
        super().__init__(n_var=n_var, n_obj=1, vtype=float,
                         xl=-100.0 * np.ones(n_var), xu=100.0 * np.ones(n_var))
        self.func_num = int(func_num)
        self.f_star = optimum(func_num)
        self._lib = load()
        self._ensure_loaded()

    @staticmethod
    def _validate(func_num: int, n_var: int) -> None:
        if func_num not in range(1, 31):
            raise ValueError('func_num must be in 1..30.')
        if n_var not in VALID_D:
            raise ValueError(f'The official suite supports D in {VALID_D}.')
        if n_var == 2 and (17 <= func_num <= 22 or func_num in (29, 30)):
            raise ValueError(f'F{func_num} is not defined for D=2.')
        if not data_available(func_num, n_var):
            raise FileNotFoundError(
                f'Missing input data for F{func_num} at D={n_var}. Run:\n'
                '  python -c "from deapsleep.src.problems.cec2017 import '
                f'fetch_data; fetch_data(dims=({n_var},))"')

    def _library(self):
        return load()

    def _prime(self):
        x = (ctypes.c_double * self.n_var)()
        f = (ctypes.c_double * 1)()
        self._lib.cec17_eval(x, f, self.n_var, 1, self.func_num)

    def _evaluate(self, X, out, *args, **kwargs):
        Xc = np.ascontiguousarray(self._points(X))
        F = np.empty(len(Xc), dtype=np.float64)
        dbl = ctypes.POINTER(ctypes.c_double)
        with lock:
            self._load()
            self._lib.cec17_eval(Xc.ctypes.data_as(dbl), F.ctypes.data_as(dbl),
                                 self.n_var, len(Xc), self.func_num)
        out['F'] = F.reshape(-1, 1)

    def error(self, X) -> np.ndarray:
        '''f(x) - f*, treated as 0 below 1e-8, as the protocol prescribes.'''
        out = {}
        self._evaluate(X, out)
        e = np.ravel(out['F']) - self.f_star
        return np.where(e <= 1e-8, 0.0, e)

def cec2017(n_var: int = 30, func_num: int = 1) -> CEC2017:
    '''
    Create a CEC2017 problem with the variable count first,
    matching the argument order used by the configuration loader
    '''
    return CEC2017(func_num=func_num, n_var=n_var)