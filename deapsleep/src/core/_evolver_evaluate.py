import numpy as np
from collections.abc import Iterable
from deapsleep.src.core import repair as rp

class EvaluationMixin:
    '''Evaluating an individual, and charging what it cost.'''

    def _evaluate(self, individual: object) -> tuple[float]:
        '''Evaluation operator.'''
        X = np.asarray(individual, dtype=self.problem.vtype).reshape(1, -1)

        # under a shared mask the host has already drawn the subspace and hung
        # it on the individual, so the scoring reads the one the variation used
        pin = getattr(individual, 'cx_mask', None)
        shares = pin is not None and hasattr(self.problem, 'pinned_mask')
        if shares:
            self.problem.pinned_mask = np.asarray(pin, bool)
        try:
            out = self.problem.evaluate(
                X,
                return_as_dictionary=True,
                use_dropout=self.problem.use_dropout
            )
        finally:
            if shares:
                self.problem.pinned_mask = None

        F = out['F'][0] if isinstance(out['F'], (list, np.ndarray)) else out['F']
        F = np.where(np.isnan(np.asarray(F, float)), np.inf, F)
        F = float(F) if F.ndim == 0 else F

        if self.constrained:

            G = np.ravel(out.get('G', []))
            H = np.ravel(out.get('H', []))

            G = np.where(np.isnan(G), np.inf, G) if G.size else G
            H = np.where(np.isnan(H), np.inf, H) if H.size else H

            individual.constraints = {'G': G, 'H': H}
            individual.violation = self._violation_of(individual.constraints)
            individual.f_raw = float(F) if np.isscalar(F) else np.asarray(F).copy()

            if self.constraint_handling == 'penalty':
                F += float(getattr(self, 'penalty_factor', 1)) * individual.violation

        mask = out.get('mask', None)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            return ((F,) if np.isscalar(F) else tuple(F), list(mask))
        else:
            return ((F,) if np.isscalar(F) else tuple(F))

    def _evalInvalid(self, individuals: Iterable[object], force_all: bool=False) -> int:
        '''Evaluate the individuals whose fitness is invalid, and return how many.'''
        if force_all:
            invalid = list(individuals)
            for ind in invalid:
                if ind.fitness.valid:
                    del ind.fitness.values
        else:
            invalid = [
                ind
                for ind in individuals
                if not ind.fitness.valid
            ]

        reserve = self._pending_extra()
        room = self._remaining() - reserve
        skipped = []
        if len(invalid) > room:
            cut = max(0, int(room))
            invalid, skipped = invalid[:cut], invalid[cut:]

        if hasattr(self, 'before_evaluation_repair'):
            repair = getattr(rp, self.before_evaluation_repair, None)
            if repair is None:
                raise ValueError(f'Unknown repair function: {self.before_evaluation_repair}')
            for ind in invalid:
                repair(ind)

        fits = self.toolbox.map(
            self.toolbox.evaluate,
            invalid
        )

        n = self._charge(len(invalid))
        n += self._charge(getattr(self.problem, 'extra_evals', 0))
        if hasattr(self.problem, 'extra_evals'):
            self.problem.extra_evals = 0
        for ind, fit in zip(invalid, fits):
            if isinstance(fit, tuple) and len(fit) == 2 and isinstance(fit[1],
                (list, tuple, np.ndarray)):
                fit_vals, mask = fit
                ind.fitness.values = fit_vals
                ind.dropped_mask = np.asarray(mask, dtype=bool)
            else:
                ind.fitness.values = fit
                ind.dropped_mask = np.ones(self.problem.n_var, dtype=bool)

        for ind in skipped:
            ind.unevaluated = True
            ind.fitness.values = tuple(
                float('inf') if w < 0 else float('-inf') for w in ind.fitness.weights)
            ind.dropped_mask = np.ones(self.problem.n_var, dtype=bool)
            if self.constrained:
                ind.constraints = {'G': np.array([self.NEVER_FEASIBLE]),
                                   'H': np.array([])}
                ind.violation = self.NEVER_FEASIBLE
                ind.f_raw = float('inf')

        if self.grad_repair and self.constrained and not self.problem.use_dropout:
            broken = [i for i in invalid
                      if self._viol(i) > 0.0 and np.random.rand() < self.grad_repair]
            if broken:
                n += sum(self._grad_repair(i) for i in broken)
                n += self._evalInvalid(broken)

        return n
