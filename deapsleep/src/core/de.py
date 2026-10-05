import numpy as np
from warnings import warn
from .evolver import Evolver
from .screening import ScreeningMixin

class DEEvolver(ScreeningMixin, Evolver):
    '''DE/rand/1/bin'''

    OPERATORS = ()

    def _setup(self) -> None:

        if self.problem.n_obj > 1:
            raise ValueError('DE supports single-objective problems only.')
        if self.problem.vtype is not float:
            warn(f'\nDE is designed for real-valued problems; got vtype={self.problem.vtype}.\n')
        if len(self.pop) < 4:
            raise ValueError(
                f'DE needs a population of at least 4 individuals; it was given {len(self.pop)}.'
                )

        self.F = float(getattr(self, 'F', 0.5))
        self.CR = float(getattr(self, 'CR', 0.9))

    def _Fi(self, i: int) -> float:
        '''Returns the scaling factor for target i (adaptive variants override this).'''
        return self.F

    def _CRi(self, i: int) -> float:
        '''Returns the cx rate for target i (adaptive variants override this).'''
        return self.CR

    def _cx_mask(self, n_var: int) -> np.ndarray:
        '''Returns the positions the cx may touch (all of them unless M2 is active).'''
        if getattr(self.problem, 'use_cx_dropout', False):
            return self.problem._cx_mask()
        return np.ones(n_var, dtype=bool)

    def _binomial_with_cr(self, cr: float, n_var: int, allowed=None) -> np.ndarray:
        '''Returns a binomial crossover mask at rate cr, one gene always from the mutant.'''
        allowed = self._cx_mask(n_var) if allowed is None else allowed
        cross = (np.random.rand(n_var) < cr) & allowed
        cross[np.random.choice(np.where(allowed)[0])] = True
        return cross

    def _binomial(self, i: int, n_var: int) -> np.ndarray:
        '''Returns a binomial crossover mask, with at least one gene from the mutant.'''
        return self._binomial_with_cr(self._CRi(i), n_var)

    def _frozen_targets(self, n: int, popD_rate: float) -> list[int]:
        '''M3: indices that take part in this generation.'''
        if not self.ispopD:
            return list(range(n))
        return [i for i in range(n) if np.random.rand() >= popD_rate]

    def _mutant(self, X: np.ndarray, i: int) -> np.ndarray:
        '''A mutant from rand/1 differential mutation with three distinct donors.'''
        n = len(X)
        r = np.random.choice(n - 1, 3, replace=False)
        r[r >= i] += 1
        return X[r[0]] + self._Fi(i) * (X[r[1]] - X[r[2]])

    def _bchm(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
        '''The individual with out-of-range components re-drawn uniformly in the box.'''
        lo = np.asarray(self.problem.xl, float)
        hi = np.asarray(self.problem.xu, float)
        bad = (u < lo) | (u > hi)
        if bad.any():
            u = u.copy()
            u[bad] = np.random.uniform(lo[bad], hi[bad])
        return u

    def _trial(self, X: np.ndarray, i: int) -> np.ndarray:
        '''Executes differential mutation, binomial crossover, then bound handling.'''
        u = np.where(self._binomial(i, X.shape[1]), self._mutant(X, i), X[i])
        return self._bchm(u, X[i])

    def _step(self, t: float) -> int:
        gen_evals = 0
        popD_rate, p_ex = self._rates(t)

        if self.isindD and self.problem.strg == 'expectation':
            self.problem.ref_values = np.mean(np.asarray(self.pop, float), axis=0)

        targets = self._frozen_targets(len(self.pop), popD_rate)
        if not targets:
            return 0

        X = np.asarray(self.pop, float)
        trials = []
        for i in targets:
            trial = self.toolbox.clone(self.pop[i])
            trial[:] = self._trial(X, i).tolist()
            del trial.fitness.values
            trials.append(trial)

        evals, rivals = self._screen([self.pop[i] for i in targets], trials, p_ex)
        gen_evals += evals

        cands = [
            (i, tr) for i, r, tr in zip(targets, rivals, trials)
            if self._better(tr, r, t)
        ]
        gen_evals += self._confirm([tr for _, tr in cands])

        for i, trial in cands:
            if self._better(trial, self.pop[i], t):
                self.pop[i] = trial

        return gen_evals
