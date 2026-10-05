import numpy as np
from ._base import _RW, _round

class PressureVessel(_RW):
    '''RC18: cost of a cylindrical vessel with hemispherical heads.'''

    RC, FBEST = 18, 5.8853327736e3
    FBEST_ROUNDED = 6.059714335e3

    def __init__(self):
        super().__init__([0.51, 0.51, 10.0, 10.0], [99.49, 99.49, 200.0, 200.0], 4)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x[:, 0] = 0.0625 * _round(x[:, 0])
        x[:, 1] = 0.0625 * _round(x[:, 1])
        x1, x2, x3, x4 = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        out['F'] = (0.6224 * x1 * x3 * x4 + 1.7781 * x2 * x3 ** 2
                    + 3.1661 * x1 ** 2 * x4 + 19.84 * x1 ** 2 * x3)[:, None]
        out['G'] = np.column_stack([
            -x1 + 0.0193 * x3,
            -x2 + 0.00954 * x3,
            -np.pi * x3 ** 2 * x4 - 4 / 3 * np.pi * x3 ** 3 + 1_296_000,
            x4 - 240,
        ])

class WeldedBeam(_RW):
    '''RC19: cost of a welded beam.'''

    RC, FBEST = 19, 1.6702177263

    def __init__(self):
        super().__init__([0.125, 0.1, 0.1, 0.1], [2.0, 10.0, 10.0, 2.0], 5)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x1, x2, x3, x4 = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        P, L, delta_max, E, G = 6000.0, 14.0, 0.25, 30e6, 12e6
        T_max, sigma_max = 13600.0, 30000.0
        Pc = (4.013 * E * np.sqrt(x3 ** 2 * x4 ** 6 / 30) / L ** 2
              * (1 - x3 / (2 * L) * np.sqrt(E / (4 * G))))
        sigma = 6 * P * L / (x4 * x3 ** 2)
        delta = 6 * P * L ** 3 / (E * x3 ** 2 * x4)
        J = 2 * (np.sqrt(2) * x1 * x2 * (x2 ** 2 / 4 + (x1 + x3) ** 2 / 4))
        R = np.sqrt(x2 ** 2 / 4 + (x1 + x3) ** 2 / 4)
        M = P * (L + x2 / 2)
        ttt = M * R / J
        tt = P / (np.sqrt(2) * x1 * x2)
        t = np.sqrt(tt ** 2 + 2 * tt * ttt * x2 / (2 * R) + ttt ** 2)
        out['F'] = (1.10471 * x1 ** 2 * x2
                    + 0.04811 * x3 * x4 * (14 + x2))[:, None]
        out['G'] = np.column_stack([
            t - T_max, sigma - sigma_max, x1 - x4, delta - delta_max, P - Pc,
        ])

class ThreeBarTruss(_RW):
    '''RC20: volume of a statically indeterminate three-bar truss.'''

    RC, FBEST = 20, 2.6389584338e2

    def __init__(self):
        super().__init__(np.zeros(2), np.ones(2), 3)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x1, x2 = x[:, 0], x[:, 1]
        r2 = np.sqrt(2)
        den = r2 * x1 ** 2 + 2 * x1 * x2
        with np.errstate(divide='ignore', invalid='ignore'):
            out['F'] = ((2 * r2 * x1 + x2) * 100)[:, None]
            out['G'] = np.column_stack([
                (r2 * x1 + x2) / den * 2 - 2,
                x2 / den * 2 - 2,
                1 / (r2 * x2 + x1) * 2 - 2,
            ])