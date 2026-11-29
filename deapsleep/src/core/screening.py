import numpy as np

class ScreeningMixin: # M1
    '''Comparing dropped rivals against trials, shared by the DE-based hosts.'''

    def _screen(self, rivals: list, trials: list, p_ex: float) -> tuple[int, list]:
        '''Evaluate r and t with IDrop (w/ exemption probability)'''
        if not self.isindD: # no IDrop
            return self._evalInvalid(trials), rivals

        # a trial built under a shared mask already carries its exemption and
        # its subspace; otherwise both are drawn here, as they always were
        exempt = self._exemptions(trials, p_ex)
        clones = [self.toolbox.clone(r) for r in rivals]
        for clone, trial in zip(clones, trials):
            pin = getattr(trial, 'cx_mask', None)
            if pin is not None:
                clone.cx_mask = pin
        full_mask = np.ones(self.problem.n_var, dtype=bool)
        evals = 0

        # exempted solutions
        self._set_dropout(False)
        for r, is_exempt in zip(clones, exempt):
            if is_exempt:
                r.dropped_mask = full_mask
        evals += self._evalInvalid([
            t for t, e in zip(trials, exempt) 
            if e
        ])

        # non-exempted solutions
        self._set_dropout(True)
        for r, is_exempt in zip(clones, exempt):
            if not is_exempt and r.fitness.valid:
                del r.fitness.values
        evals += self._evalInvalid(clones)
        evals += self._evalInvalid([
            t for t, e in zip(trials, exempt) 
            if not e
        ])
        self._set_dropout(False)

        return evals, clones

    def _confirm(self, trials: list) -> int:
        '''Re-evaluate idropped trials.'''
        if not self.isindD: # no IDrop
            return 0
        stale = [ # trials whose fitness was estimated w/ dropout
            t for t in trials 
            if not np.all(getattr(t, 'dropped_mask', True))
            ]
        for t in stale:
            del t.fitness.values
        return self._evalInvalid(stale)
