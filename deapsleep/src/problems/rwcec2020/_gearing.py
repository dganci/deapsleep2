import numpy as np
from ._base import _RW, _round

class SpeedReducer(_RW):
    '''RC15: weight of a speed reducer for a small aircraft engine.'''

    RC, FBEST = 15, 2.9944244658e3

    def __init__(self):
        super().__init__([2.6, 0.7, 17, 7.3, 7.3, 2.9, 5.0],
                         [3.6, 0.8, 28, 8.3, 8.3, 3.9, 5.5], 11)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x1, x2, x3, x4, x5, x6, x7 = (x[:, i] for i in range(7))
        out['F'] = (0.7854 * x1 * x2 ** 2 * (3.3333 * x3 ** 2 + 14.9334 * x3 - 43.0934)
                    - 1.508 * x1 * (x6 ** 2 + x7 ** 2)
                    + 7.477 * (x6 ** 3 + x7 ** 3)
                    + 0.7854 * (x4 * x6 ** 2 + x5 * x7 ** 2))[:, None]
        out['G'] = np.column_stack([
            -x1 * x2 ** 2 * x3 + 27,
            -x1 * x2 ** 2 * x3 ** 2 + 397.5,
            -x2 * x6 ** 4 * x3 * x4 ** -3 + 1.93,
            -x2 * x7 ** 4 * x3 / x5 ** 3 + 1.93,
            10 * x6 ** -3 * np.sqrt(16.91e6 + (745 * x4 / (x2 * x3)) ** 2) - 1100,
            10 * x7 ** -3 * np.sqrt(157.5e6 + (745 * x5 / (x2 * x3)) ** 2) - 850,
            x2 * x3 - 40,
            -x1 / x2 + 5,
            x1 / x2 - 12,
            1.5 * x6 - x4 + 1.9,
            1.1 * x7 - x5 + 1.9,
        ])

class PlanetaryGearTrain(_RW):
    '''RC22: planetary gear train, tooth counts and module indices.'''

    RC, FBEST = 22, 5.2576870748e-1
    PIND = np.array([3.0, 4.0, 5.0])
    MIND = np.array([1.75, 2.0, 2.25, 2.5, 2.75, 3.0])

    def __init__(self):
        super().__init__([16.51, 13.51, 13.51, 16.51, 13.51, 47.51, 0.51, 0.51, 0.51],
                         [96.49, 54.49, 51.49, 46.49, 51.49, 124.49, 3.49, 6.49, 6.49],
                         10, 1)

    def _evaluate(self, X, out, *a, **k):
        x = _round(np.abs(self._x(X)))
        N1, N2, N3, N4, N5, N6 = (x[:, i] for i in range(6))
        idx = lambda col, tab: tab[np.clip(x[:, col].astype(int) - 1,
                                          0, len(tab) - 1)]
        p, m1, m2 = idx(6, self.PIND), idx(7, self.MIND), idx(8, self.MIND)
        i01, i02, i0R = 3.11, 1.84, -3.11
        with np.errstate(divide='ignore', invalid='ignore'):
            i1 = N6 / N4
            i2 = N6 * (N1 * N3 + N2 * N4) / (N1 * N3 * (N6 - N4))
            iR = -(N2 * N6 / (N1 * N3))
            out['F'] = np.max(np.column_stack([i1 - i01, i2 - i02, iR - i0R]),
                              axis=1)[:, None]

            Dmax, d = 220.0, 0.5
            arg = (((N6 - N3) ** 2 + (N4 + N5) ** 2 - (N3 + N5) ** 2)
                   / (2 * (N6 - N3) * (N4 + N5)))
            real = np.abs(arg) <= 1.0
            beta = np.arccos(np.clip(arg, -1.0, 1.0))
            g8 = np.where(real,
                          (N3 + N5 + 2 + d) ** 2
                          - ((N6 - N3) ** 2 + (N4 + N5) ** 2
                             - 2 * (N6 - N3) * (N4 + N5)
                             * np.cos(2 * np.pi / p - beta)),
                          1e6)
            out['G'] = np.column_stack([
                m2 * (N6 + 2.5) - Dmax,
                m1 * (N1 + N2) + m1 * (N2 + 2) - Dmax,
                m2 * (N4 + N5) + m2 * (N5 + 2) - Dmax,
                np.abs(m1 * (N1 + N2) - m2 * (N6 - N3)) - m1 - m2,
                -((N1 + N2) * np.sin(np.pi / p) - N2 - 2 - d),
                -((N6 - N3) * np.sin(np.pi / p) - N3 - 2 - d),
                -((N4 + N5) * np.sin(np.pi / p) - N5 - 2 - d),
                g8,
                -(N6 - 2 * N3 - N4 - 4 - 2 * d),
                -(N6 - N4 - 2 * N5 - 4 - 2 * d),
            ])
            out['H'] = np.fmod(N6 - N4, p)[:, None]

class GearTrain(_RW):
    '''RC31: gear ratio as close as possible to 1/6.931. Unconstrained.'''

    RC, FBEST = 31, 0.0

    def __init__(self):
        super().__init__(12.0 * np.ones(4), 60.0 * np.ones(4), 0)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x1, x2, x3, x4 = (x[:, i] for i in range(4))
        out['F'] = ((1 / 6.931 - (x1 * x2) / (x3 * x4)) ** 2)[:, None]