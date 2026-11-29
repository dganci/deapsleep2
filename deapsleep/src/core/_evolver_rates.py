import numpy as np
from collections.abc import Iterable

class RateMixin:
    '''A class for managining Dropout rates and related parameters.'''

    #: The exemption and the subspace of the point being built, when M2 shares
    #: M1's mask. None whenever the two are drawn apart.
    _shared = None
    _p_ex = 0.0

    def _set_dropout(self, flag: bool) -> None:
        '''Set if to use individual-dropout with a boolean parameter.'''
        self.problem.use_dropout = flag

    def _cx_mask(self, n_var: int) -> np.ndarray:
        '''Returns the positions variation may touch (all of them unless M2 is active).'''
        self._shared = None
        if not getattr(self.problem, 'use_cx_dropout', False):
            return np.ones(n_var, dtype=bool)
        if not getattr(self.problem, 'cx_from_eval', False):
            return self.problem._cx_mask()
        # one mask: it is drawn here because the point is built before it is
        # scored, and an exempt point is varied everywhere because it will be
        # scored everywhere - which is what the GA does through varAnd
        exempt = bool(self._p_ex > 0.0 and np.random.rand() < self._p_ex)
        mask = (np.ones(n_var, dtype=bool) if exempt
                else self.problem._generate_mask())
        self._shared = (exempt, mask)
        return mask

    def _wear_mask(self, ind, plan):
        '''Hang a planned mask on the point, so its scoring reads the one its variation used.'''
        if plan is not None:
            ind.dropout_exempt, ind.cx_mask = plan
        return ind

    def _exemptions(self, inds: list, p_ex: float) -> np.ndarray:
        '''Which points are scored without dropout: as a shared mask planned, else drawn at p_ex.'''
        planned = [getattr(i, 'dropout_exempt', None) for i in inds]
        if planned and all(p is not None for p in planned):
            return np.asarray(planned, dtype=bool)
        if p_ex > 0.0:
            return np.random.rand(len(inds)) < p_ex
        return np.zeros(len(inds), dtype=bool)

    def _set_rate(self, rates: list[float], t: float) -> float:
        '''Anneal the rate at elapsed fraction t; the half-life is a fraction of the horizon too.'''
        if isinstance(rates, str):
            raise TypeError('Found a string. Try: --param="[start, end]".')
        start, end = rates

        half_life = getattr(self, 'half_life', 0.1)
        q0 = getattr(self, 'q0', 0.25)
        delta0 = getattr(self, 'delta0', 0.25)

        decay = 2.0 ** (-t / half_life)
        curr = end + (start - end) * decay

        if np.random.rand() < q0:
            delta = np.random.uniform(0.0, delta0 * decay)
            curr += delta

        curr = np.clip(curr, 0.0, 1.0)
        return curr

    def _rates(self, t: float) -> tuple[float, float]:
        '''This generation's rates, annealed when edges are given: population rate and exemption.'''
        popD_rate = 0.0
        if self.ispopD:
            popD_rate = self._set_rate(self.popD_rate, t) if self.ispopD_ann else self.popD_rate

        if self.isindD:
            self.problem.rate = self._set_rate(self.indD_rate,
                t) if self.isindD_ann else self.indD_rate

        self._p_ex = p_ex = getattr(self, 'p_exempt', 0.0)
        if isinstance(p_ex, Iterable):
            self._p_ex = p_ex = self._set_rate(p_ex, t)

        if hasattr(self.problem, 'use_cx_dropout'):
            if self.iscxD:
                self.problem.cx_rate = (
                    self._set_rate(self.cxD_rate, t) if self.iscxD_ann else self.cxD_rate
                )
                self.problem.cx_from_eval = False
                self.problem.use_cx_dropout = True
            elif self.isindD and getattr(self, 'indD_cx', False):
                self.problem.cx_rate = self.problem.rate
                self.problem.cx_from_eval = self.cx_mode == 'shared'
                self.problem.use_cx_dropout = True
            else:
                self.problem.use_cx_dropout = False

        return popD_rate, p_ex