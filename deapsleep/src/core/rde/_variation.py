# donor choice, exploitation-biased branch and trial vector of the RDE line

import numpy as np
from ..shade._math import fit, pick

def exp_ranks(n: int, kp: float) -> np.ndarray:
    '''Reference: FitTemp2[i] = exp(-i/N kp), one weight per rank position.'''
    return np.exp(-kp * np.arange(n) / n)

def linear_ranks(n: int) -> np.ndarray:
    '''Reference: FitTemp_prand[i] = 3 (N - i), one weight per rank position.'''
    return 3.0 * (n - np.arange(n))

class VariationMixin:
    '''The two donor sets, the parameters each draws, and the fused crossover.'''

    def _by_rank(self, cdf: np.ndarray, order: np.ndarray) -> int:
        '''One individual index, drawn by rank through a prepared cumulative.'''
        return int(order[pick(cdf)])

    def _standard_donors(self, chosen, ord_top, ord_front, psize, cdf_front):
        '''Reference: prand off the top psize, Rand1 rank-weighted, Rand2 uniform.'''
        n = len(ord_top)
        prand = int(ord_top[np.random.randint(psize)])
        while prand == chosen:
            prand = int(ord_top[np.random.randint(psize)])
        r1 = self._by_rank(cdf_front, ord_front)
        while r1 == prand:
            r1 = self._by_rank(cdf_front, ord_front)
        r2 = int(ord_top[np.random.randint(n)])
        while r2 == prand or r2 == r1:
            r2 = int(ord_top[np.random.randint(n)])
        return prand, r1, r2

    def _eb_donors(self, chosen, ord_top, ord_front, cdf_head, cdf_all):
        '''Reference: all three drawn by the linear rank weights, prand off the head.'''
        prand = self._by_rank(cdf_head, ord_top)
        while prand == chosen:
            prand = self._by_rank(cdf_head, ord_top)
        r1 = self._by_rank(cdf_all, ord_front)
        while r1 == prand:
            r1 = self._by_rank(cdf_all, ord_front)
        r2 = self._by_rank(cdf_all, ord_top)
        while r2 == prand or r2 == r1:
            r2 = self._by_rank(cdf_all, ord_top)
        return prand, r1, r2

    def _eb_order(self, prand, r1, r2, Xt, Xf):
        '''Reference EB_order: the three donors sorted by fitness, best first.'''
        trio = [(fit(self.pop[prand]), Xt[prand]),
                (fit(self.front[r1]), Xf[r1]),
                (fit(self.pop[r2]), Xt[r2])]
        trio.sort(key=lambda pair: pair[0])
        return [vec for _, vec in trio]

    def _eb_params(self, slot: int, t: float) -> tuple[float, float]:
        '''Reference: Cauchy F and normal Cr off a second memory with one extra slot.'''
        held = slot < self.H_mem
        mu_F = self.M_F[slot] if held else self.eb_mu_F
        F = -1.0
        while F < 0.0:
            F = mu_F + self.eb_sigma_F * np.random.standard_cauchy()
        F = min(F, 1.0)
        if t < self.f_cap_until and F > self.f_cap:
            F = self.f_cap

        if held:
            cr = (0.0 if self.M_CR[slot] < 0.0
                  else np.random.normal(self.M_CR[slot], self.eb_sigma_CR))
        else:
            cr = np.random.normal(self.eb_mu_CR, self.eb_sigma_CR)
        cr = float(np.clip(cr, 0.0, 1.0))
        for until, floor in self.cr_floors:
            if t < until:
                cr = max(cr, floor)
        return float(F), cr

    def _repair(self, u: np.ndarray, where: np.ndarray) -> np.ndarray:
        '''Reference: an out-of-box component is re-drawn uniformly inside the box.'''
        lo = np.asarray(self.problem.xl, float)
        hi = np.asarray(self.problem.xu, float)
        bad = ((u < lo) | (u > hi)) & where
        if bad.any():
            u[bad] = np.random.uniform(lo[bad], hi[bad])
        return u

    def _rde_trial(self, chosen, F, cr, donors, use_eb, perturb, Xf, Xt):
        '''Mutation, crossover, perturbation and repair in one pass, with the repaired rate.'''
        base = Xf[chosen]
        n_var = base.size
        allowed = self._cx_mask(n_var)
        cross = self._binomial_with_cr(cr, n_var, allowed)

        if use_eb:
            best, medium, worst = donors
            v = base + F * (best - base) + F * (medium - worst)
        else:
            prand, r1, r2 = donors
            v = base + F * (Xt[prand] - base) + F * (Xf[r1] - Xt[r2])

        u = np.where(cross, v, base)
        kept = ~cross & allowed
        if perturb and kept.any():
            u[kept] = base[kept] + self.sigma_loc * np.random.standard_cauchy(int(kept.sum()))

        fix = np.ones(n_var, dtype=bool) if self.repair_perturbed else cross
        return self._repair(u, fix), float(cross.sum()) / n_var
