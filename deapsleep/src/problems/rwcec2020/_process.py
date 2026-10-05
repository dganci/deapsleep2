import numpy as np
from ._base import _RW

class IndustrialRefrigeration(_RW):
    '''RC16: cost of an industrial refrigeration system, 14 variables.'''

    RC, FBEST = 16, 3.2213000814e-2

    def __init__(self):
        super().__init__(0.001 * np.ones(14), 5.0 * np.ones(14), 15)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        c = [x[:, i] for i in range(14)]
        x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14 = c
        out['F'] = (63098.88 * x2 * x4 * x12 + 5441.5 * x2 ** 2 * x12
                    + 115055.5 * x2 ** 1.664 * x6 + 6172.27 * x2 ** 2 * x6
                    + 63098.88 * x1 * x3 * x11 + 5441.5 * x1 ** 2 * x11
                    + 115055.5 * x1 ** 1.664 * x5 + 6172.27 * x1 ** 2 * x5
                    + 140.53 * x1 * x11 + 281.29 * x3 * x11 + 70.26 * x1 ** 2
                    + 281.29 * x1 * x3 + 281.29 * x3 ** 2
                    + 14437 * x8 ** 1.8812 * x12 ** 0.3424 * x10 / x14
                    * x1 ** 2 * x7 / x9
                    + 20470.2 * x7 ** 2.893 * x11 ** 0.316 * x1 ** 2)[:, None]
        out['G'] = np.column_stack([
            1.524 / x7 - 1,
            1.524 / x8 - 1,
            0.07789 * x1 - 2 / x7 * x9 - 1,
            7.05305 / x9 * x1 ** 2 * x10 / x8 / x2 / x14 - 1,
            0.0833 / x13 * x14 - 1,
            0.04771 * x10 * x8 ** 1.8812 * x12 ** 0.3424 - 1,
            0.0488 * x9 * x7 ** 1.893 * x11 ** 0.316 - 1,
            0.0099 * x1 / x3 - 1,
            0.0193 * x2 / x4 - 1,
            0.0298 * x1 / x5 - 1,
            47.136 * x2 ** 0.333 / x10 * x12 - 1.333 * x8 * x13 ** 2.1195
            + 62.08 * x13 ** 2.1195 * x8 ** 0.2 / (x12 * x10) - 1,
            0.056 * x2 / x6 - 1,
            2 / x9 - 1,
            2 / x10 - 1,
            x12 / x11 - 1,
        ])

class GasTransmission(_RW):
    '''RC29: cost of a gas transmission compressor station.'''

    RC, FBEST = 29, 2.9648954173e6

    def __init__(self):
        super().__init__([20.0, 1.0, 20.0, 0.1], [50.0, 10.0, 50.0, 60.0], 1)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x1, x2, x3, x4 = (x[:, i] for i in range(4))
        out['F'] = (8.61e5 * x1 ** 0.5 * x2 * x3 ** (-2 / 3) * x4 ** -0.5
                    + 3.69e4 * x3 + 7.72e8 / x1 * x2 ** 0.219
                    - 765.43e6 / x1)[:, None]
        out['G'] = (x4 * x2 ** -2 + x2 ** -2 - 1)[:, None]

class Himmelblau(_RW):
    '''RC32: Himmelblau's function, the classical five-variable process design.'''

    RC, FBEST = 32, -3.0665538672e4

    def __init__(self):
        super().__init__([78.0, 33.0, 27.0, 27.0, 27.0],
                         [102.0, 45.0, 45.0, 45.0, 45.0], 6)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x1, x2, x3, x4, x5 = (x[:, i] for i in range(5))
        out['F'] = (5.3578547 * x3 ** 2 + 0.8356891 * x1 * x5
                    + 37.293239 * x1 - 40792.141)[:, None]
        G1 = 85.334407 + 0.0056858 * x2 * x5 + 0.0006262 * x1 * x4 - 0.0022053 * x3 * x5
        G2 = 80.51249 + 0.0071317 * x2 * x5 + 0.0029955 * x1 * x2 + 0.0021813 * x3 ** 2
        G3 = 9.300961 + 0.0047026 * x3 * x5 + 0.0012547 * x1 * x3 + 0.0019085 * x3 * x4
        out['G'] = np.column_stack([
            G1 - 92, -G1, G2 - 110, -G2 + 90, G3 - 25, -G3 + 20,
        ])