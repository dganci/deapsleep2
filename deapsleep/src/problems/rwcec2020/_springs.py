import numpy as np
from ._base import _RW, _round

class TensionSpring(_RW):
    '''RC17: weight of a tension/compression coil spring (case 1).'''

    RC, FBEST = 17, 1.2665232788e-2

    def __init__(self):
        super().__init__([0.05, 0.25, 2.0], [2.0, 1.3, 15.0], 4)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x1, x2, x3 = x[:, 0], x[:, 1], x[:, 2]
        out['F'] = (x1 ** 2 * x2 * (x3 + 2))[:, None]
        out['G'] = np.column_stack([
            1 - (x2 ** 3 * x3) / (71785 * x1 ** 4),
            (4 * x2 ** 2 - x1 * x2) / (12566 * (x2 * x1 ** 3 - x1 ** 4))
            + 1 / (5108 * x1 ** 2) - 1,
            1 - 140.45 * x1 / (x2 ** 2 * x3),
            (x1 + x2) / 1.5 - 1,
        ])

class HelicalSpring(_RW):
    '''RC30: volume of steel wire in a helical spring (spring case 2).'''

    RC, FBEST = 30, 2.6138840583
    GAUGE = np.array([
        0.009, 0.0095, 0.0104, 0.0118, 0.0128, 0.0132, 0.014, 0.015, 0.0162,
        0.0173, 0.018, 0.020, 0.023, 0.025, 0.028, 0.032, 0.035, 0.041, 0.047,
        0.054, 0.063, 0.072, 0.080, 0.092, 0.0105, 0.120, 0.135, 0.148, 0.162,
        0.177, 0.192, 0.207, 0.225, 0.244, 0.263, 0.283, 0.307, 0.331, 0.362,
        0.394, 0.4375, 0.500])

    def __init__(self):
        super().__init__([0.51, 0.6, 0.51], [70.49, 3.0, 42.49], 8)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x1 = _round(x[:, 0])
        x2 = x[:, 1]
        x3 = self.GAUGE[np.clip(_round(x[:, 2]).astype(int) - 1,
                                0, len(self.GAUGE) - 1)]
        with np.errstate(divide='ignore', invalid='ignore'):
            out['F'] = (np.pi ** 2 * x2 * x3 ** 2 * (x1 + 2) / 4)[:, None]
            cf = (4 * x2 / x3 - 1) / (4 * x2 / x3 - 4) + 0.615 * x3 / x2
            K = (11.5e6 * x3 ** 4) / (8 * x1 * x2 ** 3)
            lf = 1000 / K + 1.05 * (x1 + 2) * x3
            sigp = 300 / K
            out['G'] = np.column_stack([
                (8000 * cf * x2) / (np.pi * x3 ** 3) - 189000,
                lf - 14,
                0.2 - x3,
                x2 - 3,
                3 - x2 / x3,
                sigp - 6,
                sigp + 700 / K + 1.05 * (x1 + 2) * x3 - lf,
                1.25 - 700 / K,
            ])