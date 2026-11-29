import numpy as np
from .base import SHADEBase
from ._math import mean_wl, randc

class LSHADEEvolver(SHADEBase):

    def _setup(self) -> None:
        super()._setup()
        self.H_mem = int(getattr(self, 'H_mem', 6))
        self.p_best = float(getattr(self, 'p_best', 0.11))
        self.arc_rate = float(getattr(self, 'arc_rate', 2.6))
        self.M_F = np.full(self.H_mem, float(getattr(self, 'mF_init', 0.5)))
        self.M_CR = np.full(self.H_mem, float(getattr(self, 'mCR_init', 0.5)))
        self._terminal = np.zeros(self.H_mem, dtype=bool)
        self._k = 0

    def _archive_cap(self) -> int:
        return int(round(self.arc_rate * len(self.pop)))

    def _sample_params(self, targets):
        '''Eqs. (1)-(2): F = randc(M_F,r, 0.1), Cr = randn(M_Cr,r, 0.1), or 0 if _|_.'''
        self._F_i, self._CR_i = {}, {}
        for i in targets:
            r = np.random.randint(self.H_mem)
            self._F_i[i] = randc(self.M_F[r], 0.1)
            self._CR_i[i] = (
                0.0 if self._terminal[r]
                else float(np.clip(np.random.normal(self.M_CR[r], 0.1), 0.0, 1.0))
            )

    def _mutant(self, X: np.ndarray, i: int) -> np.ndarray:
        '''Eq. (3): current-to-pbest/1 with x_r2 drawn from P u A.'''
        n, F = len(X), self._Fi(i)
        k = max(2, int(round(self.p_best * n)))
        i_pbest = int(self._order[np.random.randint(k)])

        r1 = np.random.randint(n)
        while r1 == i:
            r1 = np.random.randint(n)

        r2 = np.random.randint(len(self._union))
        while r2 == i or r2 == r1:
            r2 = np.random.randint(len(self._union))

        return X[i] + F * (X[i_pbest] - X[i]) + F * (X[r1] - self._union[r2])

    def _bchm(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
            '''Eq. (4): midpoint between the violated bound and the parent.'''
            lo = np.asarray(self.problem.xl, float)
            hi = np.asarray(self.problem.xu, float)
            u = np.where(u < lo, (lo + x) / 2.0, u)
            return np.where(u > hi, (hi + x) / 2.0, u)

    def _update_memory(self, sf, scr, dfs):
        '''Algorithm 1: both slots take the weighted Lehmer mean by direct assignment.'''
        if not sf:
            return
        if self._terminal[self._k] or max(scr) == 0.0:
            self._terminal[self._k] = True
        else:
            self.M_CR[self._k] = mean_wl(scr, dfs)
        self.M_F[self._k] = mean_wl(sf, dfs)
        self._k = (self._k + 1) % self.H_mem

    def _target_size(self, t: float) -> int:
        '''Eq. (10): N = round((N_min - N_init) * NFE/NFE_max + N_init).'''
        return int(round((self.n_min - self.n_init) * t + self.n_init))