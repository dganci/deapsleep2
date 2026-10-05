import numpy as np

class BudgetMixin:

    _fe = 0
    NEVER_FEASIBLE = float(np.finfo(float).max)

    def _charge(self, n: int) -> int:
        '''Charge n function evaluations to the run and return n.'''
        n = int(n)
        self._fe += n
        return n

    def _remaining(self) -> float:
        '''Evaluations left. Infinite when the run is bounded by generations.'''
        if getattr(self, 'budget', None):
            return max(0, int(self.budget) - self._fe)
        return float('inf')

    def _pending_extra(self) -> int:
        '''How many evaluations the wrapper will spend before the individuals.'''
        ask = getattr(self.problem, 'pending_extra', None)
        return int(ask()) if callable(ask) else 0

    def _scored(self) -> list:
        '''Return the list of individuals that have been evaluated.'''
        return [i for i in self.pop
                if i.fitness.valid and np.all(np.isfinite(i.fitness.values))]

    def _progress(self, gen: int) -> float:
        '''The fraction of the horizon elapsed, by budget or by generations.'''
        if getattr(self, 'budget', None):
            return min(self._fe / self.budget, 1.0)
        return gen / self.ngen

    def _elapsed(self, fallback: float) -> float:
        '''The budget fraction spent right now, for a rule read inside a generation.'''
        if getattr(self, 'budget', None):
            return min(self._fe / self.budget, 1.0)
        return fallback

    def _target_reached(self) -> bool:
        '''Return True if the target is reached, else False (only for SO-unconstrained problems).'''
        target = getattr(self, 'target', None)
        if target is None or self.constrained or self.problem.n_obj > 1:
            return False
        best = min((i.fitness.values[0] for i in self.pop if i.fitness.valid),
                   default=float('inf'))
        return best - float(target) <= float(getattr(self, 'target_tol', self.TARGET_TOL))

    def _stop(self, gen: int) -> bool:
        '''True once the target has been reached or the budget is spent.'''
        if self._target_reached():
            return True
        if getattr(self, 'budget', None):
            return self._remaining() - self._pending_extra() <= 0
        return gen >= self.ngen
