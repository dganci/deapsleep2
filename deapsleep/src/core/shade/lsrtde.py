import numpy as np
from .._success_rate import SuccessRateMixin
from ..de import DEEvolver
from ._math import as_cdf, fit, mean_wl, pick, rank_weights, remove_worst

class LSRTDEEvolver(SuccessRateMixin, DEEvolver):

    def _setup(self) -> None:
        super()._setup()

        self.n_init = len(self.pop)
        self.n_min = int(getattr(self, 'n_min', 4))
        self.H_mem = int(getattr(self, 'H_mem', 5))
        self.M_CR = np.full(self.H_mem, float(getattr(self, 'mCR_init', 1.0)))
        self._k = 0

        self.kp = float(getattr(self, 'kp', 3.0))
        self.select_exp = float(getattr(self, 'select_exp', 7.0))
        self.psize_coef = float(getattr(self, 'psize_coef', 0.7))
        self.sr = float(getattr(self, 'sr_init', 0.5))
        self.sigma_F = float(getattr(self, 'sigma_F', 0.02))
        self.sigma_CR = float(getattr(self, 'sigma_CR', 0.05))

        self.adapt_source = getattr(self, 'adapt_source', 'full')
        if self.adapt_source not in ('full', 'prescreen'):
            raise ValueError("adapt_source must be 'full' or 'prescreen'.")

        self._lo = np.asarray(self.problem.xl, float)
        self._hi = np.asarray(self.problem.xu, float)
        self.xnew = None
        self._pf = 0

    def _bchm_scalar(self, val: float, j: int) -> float:
        '''Reference: out-of-range components are re-sampled uniformly.'''
        lo, hi = self._lo[j], self._hi[j]
        return np.random.uniform(lo, hi) if (val < lo or val > hi) else val

    def _donors(self, n: int, order_top: np.ndarray, cdf: np.ndarray, free: np.ndarray, psize: int):
        '''Draw (b, pbest, r1, r2) with the reference's exact distinctness rules.'''
        b = int(free[np.random.randint(free.size)])
        prand = int(order_top[np.random.randint(psize)])
        while prand == b:
            prand = int(order_top[np.random.randint(psize)])
        r1 = pick(cdf)
        while r1 == prand:
            r1 = pick(cdf)
        r2 = int(order_top[np.random.randint(len(order_top))])
        while r2 == prand or r2 == r1:
            r2 = int(order_top[np.random.randint(len(order_top))])
        return b, prand, r1, r2

    def _trial_vector(self, b, prand, r1, r2, F, Cr, Xnew, Xtop):
        '''Fused mutation and binomial crossover.'''
        D = Xnew.shape[1]
        cross = self._binomial_with_cr(Cr, D)
        u = Xnew[b].copy()
        for j in np.where(cross)[0]:
            val = (Xnew[b][j]
                   + F * (Xtop[prand][j] - Xnew[b][j])
                   + F * (Xnew[r1][j] - Xtop[r2][j]))
            u[j] = self._bchm_scalar(val, j)
        return u, float(cross.sum()) / D

    def _step(self, t: float) -> int:
        popD_rate, p_ex = self._rates(t)
        if self.xnew is None:
            # [L-SRTDE.cpp 306] PopulFront[i] = Popul[Indices[i]]: the front opens
            # as the initial population in fitness order while the top keeps the
            # order it was drawn in, so the two are deliberately not aligned - and
            # the reference compares a front index with a top index in its donor
            # distinctness checks, which is where that alignment is felt
            order = self._order_of(self.pop)
            self.xnew = [self.toolbox.clone(self.pop[i]) for i in order]

        n = len(self.xnew)
        if self.isindD and self.problem.strg == 'expectation':
            self.problem.ref_values = np.mean(np.asarray(self.xnew, float), axis=0)

        Xnew = np.asarray(self.xnew, float)
        Xtop = np.asarray(self.pop, float)
        order_new = self._order_of(self.xnew)
        order_top = self._order_of(self.pop)
        cdf = as_cdf(rank_weights(order_new, self.kp, first_index=0))
        psize = min(self._psize(n), len(self.pop))

        frozen = (np.random.rand(n) < popD_rate if self.ispopD
                  else np.zeros(n, dtype=bool))
        free = np.where(~frozen)[0]
        if free.size == 0:
            return 0

        evals = 0
        scr, dfs, n_success, n_screen_win = [], [], 0, 0
        for _ in range(free.size):
            b, prand, r1, r2 = self._donors(n, order_top, cdf, free, psize)
            F = self._sample_F()
            Cr = float(np.clip(
                np.random.normal(self.M_CR[np.random.randint(self.H_mem)], self.sigma_CR),
                0.0, 1.0))

            u, cr_actual = self._trial_vector(b, prand, r1, r2, F, Cr, Xnew, Xtop)
            trial = self.toolbox.clone(self.xnew[b])
            trial[:] = u.tolist()
            del trial.fitness.values
            self._wear_mask(trial, self._shared)

            e, rivals = self._screen([self.xnew[b]], [trial], p_ex)
            evals += e
            if not self._better(trial, rivals[0], t):
                continue
            n_screen_win += 1
            evals += self._confirm([trial])

            base = self.xnew[b]
            if self._better(trial, base, t):
                n_success += 1
                scr.append(cr_actual)
                self.pop.append(trial)
                # [L-SRTDE.cpp 312, 396] PFIndex is clamped nowhere, so after the
                # front shrinks it can point past it. There it writes a slot
                # nothing reads again: the success still reaches the top
                # population and the global best, and is lost to the front
                if self._pf < n and not frozen[self._pf]:
                    self.xnew[self._pf] = self.toolbox.clone(trial)
                    Xnew[self._pf] = np.asarray(trial, float)
                # [L-SRTDE.cpp 394] FitDelta reads FitArrFront[TheChosenOne] after
                # line 391 has written FitArrFront[PFIndex], so a success whose
                # circular slot is its own weighs nothing in the Cr memory
                dfs.append(self._improvement(self.xnew[b], trial))
                self._pf = (self._pf + 1) % n

        self.sr = (n_screen_win / free.size if self.adapt_source == 'prescreen'
                   else n_success / free.size)
        if scr:
            self.M_CR[self._k] = 0.5 * (mean_wl(scr, dfs) + self.M_CR[self._k])
            self._k = (self._k + 1) % self.H_mem
        # the reference calls FindNSaveBest the moment a trial is accepted, so
        # its best survives a truncation that drops the individual holding it.
        # The archive has to see this generation before the window closes
        if self._archive is not None:
            self._update_archive(self._archive, self.pop)
        self._resize(t, n_success)
        return evals

    def _resize(self, t: float, n_success: int = 0) -> None:
        '''LPSR with int() truncation as in the reference.'''
        # the reference resizes on the count the generation has just reached
        n_new = max(self.n_min,
                    int((self.n_min - self.n_init) * self._elapsed(t) + self.n_init))
        if n_new < len(self.xnew):
            # [L-SRTDE.cpp 258] the same RemoveWorst the RDE line inherited
            self.xnew, _ = remove_worst(
                self.xnew, [fit(i) for i in self.xnew], n_new)
        # [L-SRTDE.cpp 401-404, RDEx.cpp 634-637] the successes of this generation
        # were written at Popul[n_old + k], but the reference sorts only
        # [0, n_new + k) - the range it recomputes NIndsCurrent to. When the
        # population shrank this generation the tail of that data, the latest
        # successes among it, is never considered for the top population
        window = n_new + n_success
        order = self._order_of(self.pop[:window])
        self.pop[:] = [self.pop[i] for i in order[:n_new]]
