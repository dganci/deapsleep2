# success-rate adaptation shared by L-SRTDE and the RDE line

import numpy as np

class SuccessRateMixin:
    '''mF, the p-best window and the truncated-normal F, all driven by SR.'''

    def _mF(self) -> float:
        '''Eq. (9): mF = 0.4 + 0.25 tanh(5 SR).'''
        return 0.4 + 0.25 * float(np.tanh(5.0 * self.sr))

    def _psize(self, n: int) -> int:
        '''Eq. (10): psize = max(2, int(coef N exp(-k SR))), int() truncation.'''
        return max(2, int(n * self.psize_coef * float(np.exp(-self.select_exp * self.sr))))

    def _sample_F(self) -> float:
        '''Reference: do F = NormRand(mF, sigma) while (F < 0 || F > 1).'''
        mF = self._mF()
        F = np.random.normal(mF, self.sigma_F)
        while F < 0.0 or F > 1.0:
            F = np.random.normal(mF, self.sigma_F)
        return float(F)
