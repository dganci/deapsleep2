import numpy as np
from copy import deepcopy

class ConstraintMixin:

    EPS_EQ = 1e-4
    TARGET_TOL = 1e-8

    def _viol(self, ind) -> float:
        '''Total constraint violation, w/ CEC tolerance on equalities.'''
        cached = getattr(ind, 'violation', None)
        if cached is not None:
            return float(cached)
        return self._violation_of(getattr(ind, 'constraints', None))

    def _violation_of(self, c) -> float:
        '''Returns the violation of a constraint pair.'''
        if not c:
            return 0.0
        return float(
            np.sum(np.maximum(0.0, c['G'])) 
            + np.sum(np.maximum(0.0, np.abs(c['H']) - self.EPS_EQ))
        )

    def _eps_level(self, t: float) -> float:
        '''Takahama & Sakai (2006): eps(t) = eps0 (1 - t/Tc)^cp while t < Tc, then 0.'''
        e0 = getattr(self, '_eps0', 0.0)
        if not e0:
            return 0.0
        Tc = float(getattr(self, 'eps_Tc', 0.2))
        return e0 * (1.0 - t / Tc) ** float(getattr(self, 'eps_cp', 5.0)) if t < Tc else 0.0

    @staticmethod
    def _estimated(ind) -> bool:
        '''True when this fitness came from a dropout evaluation (M1).'''
        return not np.all(getattr(ind, 'dropped_mask', True))

    def _better(self, a, b, t: float = 1.0) -> bool:
        '''Deb's three rules, optionally eps-relaxed.'''
        if not self.constrained:
            return a.fitness >= b.fitness
        if self._estimated(a) or self._estimated(b):
            return a.fitness >= b.fitness
        lvl = self._eps_level(t)
        va, vb = self._viol(a), self._viol(b)
        va = 0.0 if va <= lvl else va
        vb = 0.0 if vb <= lvl else vb
        if va <= 0.0 and vb <= 0.0:
            return a.fitness >= b.fitness
        if va <= 0.0:
            return True
        if vb <= 0.0:
            return False
        return va < vb or (va == vb and a.fitness >= b.fitness)

    def _update_archive(self, archive, pop) -> None:
        '''Feed the Hall of Fame / Pareto front.'''
        if not self.constrained:
            archive.update(pop)
            return
        feas = [i for i in pop if self._viol(i) <= 0.0]
        if feas:
            if not self._seen_feasible:
                archive.clear()
                self._seen_feasible = True
            archive.update(feas)
        elif not self._seen_feasible:
            archive.update(pop)
            self._offer_infeasible(pop)

    def _offer_infeasible(self, pop) -> None:
        '''Keep the best infeasible points seen so far under the feasibility rules.'''
        if self.problem.n_obj > 1:
            return
        keep = max(1, int(getattr(self, 'hof', 1) or 1))
        best = self._infeasible
        for ind in pop:
            if not ind.fitness.valid:
                continue
            key = (self._viol(ind), float(np.ravel(ind.fitness.values)[0]))
            if len(best) >= keep and key >= best[-1][0]:
                continue
            if any(key == held for held, _ in best):
                continue
            best.append((key, deepcopy(ind)))
            best.sort(key=lambda entry: entry[0])
            del best[keep:]

    def _reported_archive(self, archive):
        '''The archive to report, falling back to the best infeasible when none is feasible.'''
        if not (self.constrained and not self._seen_feasible and self._infeasible):
            return archive
        return [ind for _, ind in self._infeasible]

    def _improvement(self, par, trial) -> float:
        '''Return the improvement in fitness or violation, depending on the problem type.'''
        f = lambda ind: float(np.ravel(ind.fitness.values)[0])
        if self.constrained and (self._viol(par) > 0.0 or self._viol(trial) > 0.0):
            return abs(self._viol(par) - self._viol(trial))
        return abs(f(par) - f(trial))

    def _order_of(self, pop) -> np.ndarray:
        '''Return a population index sorted by fitness and violation.'''
        f = np.array([float(np.ravel(i.fitness.values)[0]) for i in pop])
        if not self.constrained:
            return np.argsort(f)
        v = np.array([self._viol(i) for i in pop])
        return np.lexsort((f, np.where(v > 0, v, 0.0), v > 0))

    def _cmat(self, X):
        '''Return the constraint matrix for a population, with CEC tolerance on equalities.'''
        X = np.atleast_2d(np.asarray(X, float))
        out = self._raw.evaluate(X, return_as_dictionary=True)
        G = np.asarray(out.get('G', np.empty((len(X), 0)))).reshape(len(X), -1)
        H = np.asarray(out.get('H', np.empty((len(X), 0)))).reshape(len(X), -1)
        return np.hstack([np.maximum(0.0, G),
                          np.sign(H) * np.maximum(0.0, np.abs(H) - self.EPS_EQ)])

    def _cvec(self, x, idx=None):
        '''The violation vector at one point; idx picks the same components elsewhere.'''
        c = self._cmat(np.asarray(x, float).reshape(1, -1))[0]
        return (c[idx], idx) if idx is not None else (c[c != 0.0], np.flatnonzero(c))

    def _grad_repair(self, ind) -> int:
        '''Gradient repair (Takahama & Sakai 2006): a Newton step -J^+ c toward feasibility.'''
        lo = np.asarray(self.problem.xl, float)
        hi = np.asarray(self.problem.xu, float)
        x = np.clip(np.asarray(ind, float), lo, hi)
        used = 0
        if self._remaining() <= 0:
            return 0
        c, idx = self._cvec(x)
        used += self._charge(1)
        for _ in range(self.grad_steps):
            if not c.size:
                break
            if self._remaining() < x.size + 1:
                break
            h = 1e-6 * np.maximum(1.0, np.abs(x))
            XP = np.tile(x, (x.size, 1))
            XP[np.arange(x.size), np.arange(x.size)] = np.minimum(x + h, hi)
            J = ((self._cmat(XP)[:, idx] - c) / h[:, None]).T
            used += self._charge(x.size)
            try:
                d = -np.linalg.pinv(J) @ c
            except np.linalg.LinAlgError:
                break
            norm, alpha = np.abs(c).sum(), 1.0
            while alpha > 1e-3 and self._remaining() > 0:
                xn = np.clip(x + alpha * d, lo, hi)
                cn, idn = self._cvec(xn)
                used += self._charge(1)
                if np.abs(cn).sum() < norm:
                    x, c, idx = xn, cn, idn
                    break
                alpha /= 2
            else:
                break
        ind[:] = x.tolist()
        del ind.fitness.values
        return used
