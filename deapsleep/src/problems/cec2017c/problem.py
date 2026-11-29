import ctypes
import numpy as np
from pymoo.core.problem import Problem
from .._suite import NativeProblem
from ._data import VALID_D, data_available
from ._lib import HERE, load, lock

EPS_EQ = 1e-4

class CEC2017C(NativeProblem, Problem):
    '''No f* known'''

    STATE, RESET, HERE = 'cop_state', 'cop_reset', HERE

    def __init__(self, func_num: int, n_var: int = 30):
        self._validate(func_num, n_var)
        lib = load()
        ng, nh, ngA, nhA, border = (ctypes.c_int(0) for _ in range(5))
        lib.cop_meta(int(func_num), ctypes.byref(ngA), ctypes.byref(nhA),
                     ctypes.byref(ng), ctypes.byref(nh), ctypes.byref(border))
        b = float(border.value)
        super().__init__(n_var=n_var, n_obj=1,
                         n_ieq_constr=ng.value, n_eq_constr=nh.value,
                         vtype=float,
                         xl=-b * np.ones(n_var), xu=b * np.ones(n_var))
        self.func_num = int(func_num)
        self._ng_alloc, self._nh_alloc = ngA.value, nhA.value
        self._lib = lib
        self._ensure_loaded()

    @staticmethod
    def _validate(func_num: int, n_var: int) -> None:
        if func_num not in range(1, 29):
            raise ValueError('func_num must be in 1..28.')
        if n_var not in VALID_D:
            raise ValueError(f'The official suite supports D in {VALID_D}.')
        if not data_available(func_num, n_var):
            raise FileNotFoundError(
                f'Missing input data for C{func_num:02d} at D={n_var}. Install it '
                'from a clone of https://github.com/P-N-Suganthan/CEC2017 :\n'
                '  python -c "from deapsleep.src.problems.cec2017c import '
                "import_data; import_data('~/CEC2017')\"")

    def _library(self):
        return load()

    def _prime(self):
        self._call(np.zeros((1, self.n_var)))

    def _call(self, X):
        '''Evaluate under the caller's lock discipline; returns (F, G, H).'''
        Xc = np.ascontiguousarray(X, dtype=np.float64)
        n = len(Xc)
        F = np.empty(n, dtype=np.float64)
        G = np.zeros((n, self._ng_alloc), dtype=np.float64)
        H = np.zeros((n, self._nh_alloc), dtype=np.float64)
        dbl = ctypes.POINTER(ctypes.c_double)
        self._lib.cop_eval(Xc.ctypes.data_as(dbl), F.ctypes.data_as(dbl),
                           G.ctypes.data_as(dbl), H.ctypes.data_as(dbl),
                           self.n_var, n, self.func_num)
        return F, G, H

    def _evaluate(self, X, out, *args, **kwargs):
        X = self._points(X)
        with lock:
            self._load()
            F, G, H = self._call(X)
        out['F'] = F.reshape(-1, 1)
        if self.n_ieq_constr:
            out['G'] = G[:, :self.n_ieq_constr]
        if self.n_eq_constr:
            out['H'] = H[:, :self.n_eq_constr]

    def violation(self, X) -> np.ndarray:
        '''v, the quantity the competition ranks infeasible runs by.'''
        out = {}
        self._evaluate(X, out)
        parts = []
        if self.n_ieq_constr:
            parts.append(np.maximum(0.0, out['G']))
        if self.n_eq_constr:
            h = np.abs(out['H'])
            parts.append(np.where(h - EPS_EQ > 0.0, h, 0.0))
        if not parts:
            return np.zeros(len(np.atleast_2d(X)))
        return np.hstack(parts).mean(axis=1)

def cec2017c(n_var: int = 30, func_num: int = 1) -> CEC2017C:
    '''Factory with n_var first, which is the signature the configuration loader passes to a.'''
    return CEC2017C(func_num=func_num, n_var=n_var)