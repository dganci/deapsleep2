import numpy as np
from ._base import _RW

class DiskClutchBrake(_RW):
    '''RC21: mass of a multiple-disk clutch brake.'''

    RC, FBEST = 21, 2.3524245790e-1

    def __init__(self):
        super().__init__([60.0, 90.0, 1.0, 0.0, 2.0],
                         [80.0, 110.0, 3.0, 1000.0, 9.0], 8)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        x1, x2, x3, x4, x5 = (x[:, i] for i in range(5))
        Mf, Ms, Iz, n, Tmax, s, delta = 3.0, 40.0, 55.0, 250.0, 15.0, 1.5, 0.5
        Vsrmax, rho, pmax, mu, Lmax, delR = 10.0, 0.0000078, 1.0, 0.6, 30.0, 20.0
        with np.errstate(divide='ignore', invalid='ignore'):
            Rsr = 2.0 / 3.0 * (x2 ** 3 - x1 ** 3) / (x2 ** 2 * x1 ** 2)
            Vsr = np.pi * Rsr * n / 30
            A = np.pi * (x2 ** 2 - x1 ** 2)
            Prz = x4 / A
            w = np.pi * n / 30
            Mh = 2 / 3 * mu * x4 * x5 * (x2 ** 3 - x1 ** 3) / (x2 ** 2 - x1 ** 2)
            T = Iz * w / (Mh + Mf)
            out['F'] = (np.pi * (x2 ** 2 - x1 ** 2) * x3 * (x5 + 1) * rho)[:, None]
            out['G'] = np.column_stack([
                -x2 + x1 + delR,
                (x5 + 1) * (x3 + delta) - Lmax,
                Prz - pmax,
                Prz * Vsr - pmax * Vsrmax,
                Vsr - Vsrmax,
                T - Tmax,
                s * Ms - Mh,
                -T,
            ])

class StepConePulley(_RW):
    '''RC23: mass of a four-step cone pulley, three equalities on belt length.'''

    RC, FBEST = 23, 1.6069868725e1

    def __init__(self):
        super().__init__(np.zeros(5), [60.0, 60.0, 90.0, 90.0, 90.0], 8, 3)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        d1, d2, d3, d4, w = (x[:, i] * 1e-3 for i in range(5))
        N, N1, N2, N3, N4 = 350.0, 750.0, 450.0, 250.0, 150.0
        rho, a, mu, s, t = 7200.0, 3.0, 0.35, 1.75e6, 8e-3
        with np.errstate(divide='ignore', invalid='ignore'):
            out['F'] = (rho * w * np.pi / 4 * (
                d1 ** 2 * (1 + (N1 / N) ** 2) + d2 ** 2 * (1 + (N2 / N) ** 2)
                + d3 ** 2 * (1 + (N3 / N) ** 2) + d4 ** 2 * (1 + (N4 / N) ** 2)
            ))[:, None]

            def C(d, Ni):
                return (np.pi * d / 2 * (1 + Ni / N)
                        + (Ni / N - 1) ** 2 * d ** 2 / (4 * a) + 2 * a)

            def arc(d, Ni):
                return np.arcsin(np.clip((Ni / N - 1) * d / (2 * a), -1.0, 1.0))

            def R(d, Ni):
                return np.exp(mu * (np.pi - 2 * arc(d, Ni)))

            def P(d, Ni):
                return (s * t * w * (1 - np.exp(-mu * (np.pi - 2 * arc(d, Ni))))
                        * np.pi * d * Ni / 60)

            pairs = ((d1, N1), (d2, N2), (d3, N3), (d4, N4))
            Pmin = 0.75 * 745.6998
            out['G'] = np.column_stack(
                [-R(d, Ni) + 2 for d, Ni in pairs]
                + [-P(d, Ni) + Pmin for d, Ni in pairs])
            out['H'] = np.column_stack([C(d1, N1) - C(d, Ni)
                                        for d, Ni in pairs[1:]])
