# shared by L-SHADE and NL-SHADE-RSP

import numpy as np

from ..de import DEEvolver
class SHADEBase(DEEvolver):
    SELECTION_MODES = ('generational', 'sequential')

    def _setup(self) -> None:
        super()._setup()
        self.n_init = len(self.pop)
        self.n_min = int(getattr(self, 'n_min', 4))

        self.selection_mode = getattr(self, 'selection_mode', 'generational')
        if self.selection_mode not in self.SELECTION_MODES:
            raise ValueError(f'selection_mode must be one of {self.SELECTION_MODES}.')

        self.archive = []
        self._F_i, self._CR_i = {}, {}
        self._t = 0.0

    def _Fi(self, i: int) -> float:
        return self._F_i.get(i, self.F)

    def _CRi(self, i: int) -> float:
        return self._CR_i.get(i, self.CR)

    def _sample_params(self, targets: list[int]) -> None:
        raise NotImplementedError

    def _update_memory(self, sf: list, scr: list, dfs: list) -> None:
        raise NotImplementedError

    def _target_size(self, t: float) -> int:
        raise NotImplementedError

    def _bchm(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _archive_cap(self) -> int:
        raise NotImplementedError

    def _record_success(self, i: int, df: float, par=None) -> None:
        '''Hook for hosts that adapt on donor provenance (NL-SHADE-RSP).'''

    def _push_archive(self, vec: list) -> None:
        '''Grow until the cap, then replace a random entry (JADE/L-SHADE).'''
        cap = self._archive_cap()
        if cap <= 0:
            return
        if len(self.archive) < cap:
            self.archive.append(vec)
        else:
            self.archive[np.random.randint(cap)] = vec

    def _reduce(self, t: float) -> None:
        '''Population-size reduction on the elapsed fraction t of the run horizon.'''
        n_new = max(self.n_min, self._target_size(t))
        if n_new < len(self.pop):
            order = self._order_of(self.pop)
            self.pop[:] = [self.pop[k] for k in order[:n_new]]
        cap = self._archive_cap()
        while len(self.archive) > cap:
            self.archive.pop(np.random.randint(len(self.archive)))

    def _trial(self, X: np.ndarray, i: int) -> np.ndarray:
        u = np.where(self._binomial(i, X.shape[1]), self._mutant(X, i), X[i])
        return self._bchm(u, X[i])

    def _begin_generation(self, t: float):
        '''Freeze the ordering and the donor pool, then draw (F, Cr).'''
        self._t = t
        if self.isindD and self.problem.strg == 'expectation':
            self.problem.ref_values = np.mean(np.asarray(self.pop, float), axis=0)

        self._order = self._order_of(self.pop)
        self._probs = None
        self._use_archive = {}
        self._df_A = self._df_P = 0.0

        popD_rate, p_ex = self._rates(t)
        targets = self._frozen_targets(len(self.pop), popD_rate)
        if targets:
            self._sample_params(targets)

        X = np.asarray(self.pop, float)
        self._union = (
            X if not self.archive
            else np.vstack([X, np.asarray(self.archive, float)])
        )
        return targets, X, p_ex

    def _make_trial(self, X: np.ndarray, i: int):
        trial = self.toolbox.clone(self.pop[i])
        trial[:] = self._trial(X, i).tolist()
        del trial.fitness.values
        return self._wear_mask(trial, self._shared)

    def _accept(self, i: int, trial, sf, scr, dfs) -> bool:
        '''Apply the exact comparison.'''
        par = self.pop[i]
        replace = self._better(trial, par, self._t)
        success = replace and not self._better(par, trial, self._t)
        if success:
            self._push_archive(list(par))
            sf.append(self._Fi(i))
            scr.append(self._CRi(i))
            df = self._improvement(par, trial)
            dfs.append(df)
            self._record_success(i, df, par)
        if replace:
            self.pop[i] = trial
        return success

    def _finish_generation(self, t, n_targets, n_success, n_screen_win, sf, scr, dfs):
        self._update_memory(sf, scr, dfs)
        self._reduce(t)

    def _step(self, t: float) -> int:
        targets, X, p_ex = self._begin_generation(t)
        if not targets:
            return 0
        run = (self._step_sequential if self.selection_mode == 'sequential'
               else self._step_generational)
        return run(t, targets, X, p_ex)

    def _step_generational(self, t, targets, X, p_ex) -> int:
        '''Two loops, as in L-SHADE Algorithm 2 and the public L-SHADE-RSP code.'''
        trials = [self._make_trial(X, i) for i in targets]
        evals, rivals = self._screen([self.pop[i] for i in targets], trials, p_ex)

        won = [self._better(tr, r, t) for r, tr in zip(rivals, trials)]
        cands = [(i, tr) for i, tr, w in zip(targets, trials, won) if w]
        evals += self._confirm([tr for _, tr in cands])

        sf, scr, dfs = [], [], []
        n_success = sum(self._accept(i, tr, sf, scr, dfs) for i, tr in cands)
        self._finish_generation(t, len(targets), n_success, sum(won), sf, scr, dfs)
        return evals

    def _step_sequential(self, t, targets, X, p_ex) -> int:
        '''One loop: the replacement is applied immediately.'''
        evals = 0
        sf, scr, dfs, n_success, n_screen_win = [], [], [], 0, 0
        for i in targets:
            trial = self._make_trial(X, i)
            e, rivals = self._screen([self.pop[i]], [trial], p_ex)
            evals += e
            if not self._better(trial, rivals[0], t):
                continue
            n_screen_win += 1
            evals += self._confirm([trial])
            if self._accept(i, trial, sf, scr, dfs):
                n_success += 1
                X[i] = np.asarray(self.pop[i], float)
                self._union[i] = X[i]

        self._finish_generation(t, len(targets), n_success, n_screen_win, sf, scr, dfs)
        return evals
