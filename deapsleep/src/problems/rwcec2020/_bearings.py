import numpy as np
from ._base import _RW, _round

class ThrustBearing(_RW):
    '''RC25: power loss of a hydrostatic thrust bearing.'''

    RC, FBEST = 25, 1.6254428092e3

    def __init__(self):
        super().__init__([1.0, 1.0, 1e-6, 1.0], [16.0, 16.0, 16e-6, 16.0], 7)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        R, Ro, mu, Q = (x[:, i] for i in range(4))
        gamma, C, n, C1 = 0.0307, 0.5, -3.55, 10.04
        Ws, Pmax, delTmax, hmin, gg, N = 101000.0, 1000.0, 50.0, 0.001, 386.4, 750.0
        with np.errstate(divide='ignore', invalid='ignore'):
            P = (np.log10(np.log10(8.122e6 * mu + 0.8)) - C1) / n
            delT = 2 * (10.0 ** P - 560)
            Ef = 9336 * Q * gamma * C * delT
            h = ((2 * np.pi * N / 60) ** 2 * 2 * np.pi * mu / Ef
                 * (R ** 4 / 4 - Ro ** 4 / 4) - 1e-5)
            Po = (6 * mu * Q / (np.pi * h ** 3)) * np.log(R / Ro)
            W = np.pi * Po / 2 * (R ** 2 - Ro ** 2) / (np.log(R / Ro) - 1e-5)
            out['F'] = ((Q * Po / 0.7 + Ef) / 12)[:, None]
            out['G'] = np.column_stack([
                Ws - W,
                Po - Pmax,
                delT - delTmax,
                hmin - h,
                Ro - R,
                gamma / (gg * Po) * (Q / (2 * np.pi * R * h)) - 0.001,
                W / (np.pi * (R ** 2 - Ro ** 2) + 1e-5) - 5000,
            ])

class RollingElementBearing(_RW):
    '''RC28: dynamic load capacity of a rolling element bearing.'''

    RC, FBEST = 28, 1.4614135715e4

    def __init__(self):
        super().__init__([125.0, 10.5, 4.51, 0.515, 0.515, 0.4, 0.6, 0.3, 0.02, 0.6],
                         [150.0, 31.5, 50.49, 0.6, 0.6, 0.5, 0.7, 0.4, 0.1, 0.85], 9)

    def _evaluate(self, X, out, *a, **k):
        x = self._x(X)
        Dm, Db = x[:, 0], x[:, 1]
        Z = _round(x[:, 2])
        fi, fo, KDmin, KDmax, eps, e, chi = (x[:, i] for i in range(3, 10))
        D, d, Bw = 160.0, 90.0, 30.0
        T = D - d - 2 * Db
        with np.errstate(divide='ignore', invalid='ignore'):
            phi_o = 2 * np.pi - 2 * np.arccos(np.clip(
                (((D - d) * 0.5 - 0.75 * T) ** 2 + (0.5 * D - 0.25 * T - Db) ** 2
                 - (0.5 * d + 0.25 * T) ** 2)
                / (2 * (0.5 * (D - d) - 0.75 * T) * (0.5 * D - 0.25 * T - Db)),
                -1.0, 1.0))
            gamma = Db / Dm
            fc = (37.91 * (1 + (1.04 * ((1 - gamma) / (1 + gamma)) ** 1.72
                                * (fi * (2 * fo - 1) / (fo * (2 * fi - 1))) ** 0.41
                                ) ** (10 / 3)) ** -0.3
                  * (gamma ** 0.3 * (1 - gamma) ** 1.39 / (1 + gamma) ** (1 / 3))
                  * (2 * fi / (2 * fi - 1)) ** 0.41)
            f = np.where(Db > 25.4,
                         3.647 * fc * Z ** (2 / 3) * Db ** 1.4,
                         fc * Z ** (2 / 3) * Db ** 1.8)
            out['F'] = f[:, None]
            out['G'] = np.column_stack([
                Z - 1 - phi_o / (2 * np.arcsin(np.clip(Db / Dm, -1.0, 1.0))),
                KDmin * (D - d) - 2 * Db,
                2 * Db - KDmax * (D - d),
                chi * Bw - Db,
                0.5 * (D + d) - Dm,
                Dm - (0.5 + e) * (D + d),
                eps * Db - 0.5 * (D - Dm - Db),
                0.515 - fi,
                0.515 - fo,
            ])
