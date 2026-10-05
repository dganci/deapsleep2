import numpy as np
from collections.abc import Iterable

class RateMixin:
    '''A class for managining Dropout rates and related parameters.'''

    def _set_dropout(self, flag: bool) -> None:
        '''Set if to use individual-dropout with a boolean parameter.'''
        self.problem.use_dropout = flag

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

        if hasattr(self.problem, 'use_cx_dropout'):
            if self.iscxD:
                self.problem.cx_rate = (
                    self._set_rate(self.cxD_rate, t) if self.iscxD_ann else self.cxD_rate
                )
                self.problem.cx_from_eval = False
                self.problem.use_cx_dropout = True
            elif self.isindD and getattr(self, 'indD_cx', False):
                self.problem.cx_rate = self.problem.rate
                self.problem.cx_from_eval = True
                self.problem.use_cx_dropout = True
            else:
                self.problem.use_cx_dropout = False

        p_ex = getattr(self, 'p_exempt', 0.0)
        if isinstance(p_ex, Iterable):
            p_ex = self._set_rate(p_ex, t)

        return popD_rate, p_ex