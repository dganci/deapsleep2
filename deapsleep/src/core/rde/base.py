import numpy as np
from .._success_rate import SuccessRateMixin
from ..de import DEEvolver
from ..shade._math import as_cdf, fit, mean_wl, remove_worst
from ._variation import VariationMixin, exp_ranks, linear_ranks

class RDEBase(SuccessRateMixin, VariationMixin, DEEvolver):
    '''Two populations of size N, an exploitation-biased branch and a local perturbation.'''

    OPERATORS = ()

    # what a published variant changes; the configuration still wins over both
    DEFAULTS: dict = {}

    def _setup(self) -> None:
        for key, value in self.DEFAULTS.items():
            if not hasattr(self, key):
                setattr(self, key, value)
        super()._setup()
        self.n_init = len(self.pop)
        self.n_min = int(getattr(self, 'n_min', 4))
        if self.n_min < 4:
            # the donor draws retry until they are distinct, and below four
            # individuals a draw can have no valid answer left to find
            raise ValueError('n_min must be at least 4 on the RDE hosts; '
                             f'it was {self.n_min}.')
        self.H_mem = int(getattr(self, 'H_mem', 5))
        self.M_F = np.full(self.H_mem, float(getattr(self, 'mF_init', 1.0)))
        self.M_CR = np.full(self.H_mem, float(getattr(self, 'mCR_init', 1.0)))
        self._k = 0

        self.kp = float(getattr(self, 'kp', 3.0))
        self.sr = float(getattr(self, 'sr_init', 0.5))
        self.sigma_F = float(getattr(self, 'sigma_F', 0.02))
        self.sigma_CR = float(getattr(self, 'sigma_CR', 0.05))
        self.select_exp = float(getattr(self, 'select_exp', 7.0))
        self.psize_coef = float(getattr(self, 'psize_coef', 0.7))
        self.head_coef = float(getattr(self, 'head_coef', 0.17))

        self.eb_rate_init = float(getattr(self, 'eb_rate_init', 0.7))
        self.eb_rate = self.eb_rate_init
        self.eb_early_frac = float(getattr(self, 'eb_early_frac', 0.7))
        self.eb_rand_mult = float(getattr(self, 'eb_rand_mult', 2.0))
        self.eb_sigma_F = float(getattr(self, 'eb_sigma_F', 0.1))
        self.eb_mu_F = float(getattr(self, 'eb_mu_F', 0.9))
        self.eb_sigma_CR = float(getattr(self, 'eb_sigma_CR', 0.1))
        self.eb_mu_CR = float(getattr(self, 'eb_mu_CR', 0.9))
        self.eb_gate_scaled = bool(getattr(self, 'eb_gate_scaled', True))
        self.f_cap_until = float(getattr(self, 'f_cap_until', 0.6))
        self.f_cap = float(getattr(self, 'f_cap', 0.7))
        self.cr_floors = tuple(getattr(self, 'cr_floors', ((0.25, 0.7), (0.5, 0.6))))

        self.p_perturb = float(getattr(self, 'p_perturb', 0.4))
        self.sigma_loc = float(getattr(self, 'sigma_loc', 0.1))
        self.repair_perturbed = bool(getattr(self, 'repair_perturbed', True))

        self.adapt_source = getattr(self, 'adapt_source', 'full')
        if self.adapt_source not in ('full', 'prescreen'):
            raise ValueError("adapt_source must be 'full' or 'prescreen'.")

        self.front = None
        self._mass = None
        self._pf = 0

    def _open(self) -> None:
        '''The front starts as the initial population in fitness order.'''
        order = self._order_of(self.pop)
        self.front = [self.toolbox.clone(self.pop[i]) for i in order]
        self._mass = np.array([fit(i) for i in self.front], float)

    def _step(self, t: float) -> int:
        popD_rate, p_ex = self._rates(t)
        if self.front is None:
            self._open()

        n = len(self.front)
        if self.isindD and self.problem.strg == 'expectation':
            self.problem.ref_values = np.mean(np.asarray(self.front, float), axis=0)

        Xf = np.asarray(self.front, float)
        Xt = np.asarray(self.pop, float)
        ord_top = self._order_of(self.pop)
        ord_front = self._order_of(self.front)
        cdf_front = as_cdf(exp_ranks(n, self.kp))
        linear = linear_ranks(n)
        cdf_all = as_cdf(linear)
        psize = min(self._psize(n), n)
        cdf_head = as_cdf(linear[:self._head(n, t)])

        frozen = (np.random.rand(n) < popD_rate if self.ispopD
                  else np.zeros(n, dtype=bool))
        free = np.where(~frozen)[0]
        if free.size == 0:
            return 0

        # the reference keeps one slot per front index, written by the last trial
        # that targeted it; a slot no trial reached never counts as an improvement
        trial_fit = np.full(n, np.inf)
        took_eb = np.zeros(n, dtype=bool)
        evals, scr, sf, dfs, screened = 0, [], [], [], 0

        for _ in range(free.size):
            chosen = int(free[np.random.randint(free.size)])
            slot = np.random.randint(self.H_mem)
            eb_slot = np.random.randint(self.H_mem + 1)

            donors = self._standard_donors(chosen, ord_top, ord_front, psize, cdf_front)
            F = self._sample_F()
            cr = float(np.clip(np.random.normal(self.M_CR[slot], self.sigma_CR), 0.0, 1.0))

            now = self._elapsed(t)
            use_eb = self._use_eb(now)
            if use_eb:
                donors = self._eb_order(
                    *self._eb_donors(chosen, ord_top, ord_front, cdf_head, cdf_all), Xt, Xf)
                F, cr = self._eb_params(eb_slot, now)
            perturb = np.random.rand() < self.p_perturb

            u, actual = self._rde_trial(chosen, F, cr, donors, use_eb, perturb, Xf, Xt)
            trial = self.toolbox.clone(self.front[chosen])
            trial[:] = u.tolist()
            del trial.fitness.values
            self._wear_mask(trial, self._shared)

            base = self.front[chosen]
            spent, rivals = self._screen([base], [trial], p_ex)
            evals += spent
            won = self._better(trial, rivals[0], t)
            if won:
                screened += 1
                evals += self._confirm([trial])
            # D1: the branch rate is an adaptation, so it is fed exact values only
            if won or not self.isindD:
                took_eb[chosen] = use_eb
                trial_fit[chosen] = fit(trial)
            if not won:
                continue

            if self._better(trial, base, t):
                scr.append(actual)
                sf.append(F)
                self.pop.append(trial)
                # the reference never clamps PFIndex when the front shrinks, so the
                # first success after a resize can land past the live front. There it
                # writes a slot nothing reads again: the improvement reaches the top
                # population and the global best, and is lost to the front
                if self._pf < n and not frozen[self._pf]:
                    self.front[self._pf] = self.toolbox.clone(trial)
                    Xf[self._pf] = np.asarray(trial, float)
                # FitDelta is read after that write, so a success whose circular slot
                # is the one it came from weighs nothing in the memory update. It is
                # one success in n, which is one in four once LPSR has done its work
                dfs.append(self._improvement(self.front[chosen], trial))
                self._pf = (self._pf + 1) % n

        self._update_eb_rate(took_eb, trial_fit)
        self._mass = np.array([fit(i) for i in self.front], float)
        self.sr = (screened if self.adapt_source == 'prescreen' else len(scr)) / free.size
        # the reference calls FindNSaveBest the moment a trial is accepted, so
        # its best survives a truncation that drops the individual holding it.
        # The archive has to see this generation before the window closes
        if self._archive is not None:
            self._update_archive(self._archive, self.pop)
        self._resize(t, len(scr))
        self._update_memory(scr, sf, dfs)
        return evals

    def _head(self, n: int, t: float) -> int:
        '''Reference: psizeval2 = int(0.17 N (1 - 0.5 NFE/MaxFE)), at least two.'''
        return min(n, max(2, int(n * self.head_coef * (1.0 - 0.5 * t))))

    def _use_eb(self, t: float) -> bool:
        '''Reference: the draw is held at rand_mult early, which shuts the branch.'''
        draw = np.random.rand()
        if t < self.eb_early_frac:
            draw = self.eb_rand_mult
        scale = (1.0 - t) if self.eb_gate_scaled else 1.0
        return bool(draw * scale < self.eb_rate)

    def _update_eb_rate(self, took_eb, trial_fit) -> None:
        '''Reference: the branch rate becomes the EB share of the improvement won.'''
        gain = np.zeros(len(trial_fit))
        hit = np.isfinite(trial_fit) & (trial_fit <= self._mass)
        gain[hit] = self._mass[hit] - trial_fit[hit]
        eb, plain = float(gain[took_eb].sum()), float(gain[~took_eb].sum())
        self.eb_rate = eb / (eb + plain) if eb > 0.0 and plain > 0.0 else self.eb_rate_init

    def _update_memory(self, scr, sf, dfs) -> None:
        '''Reference: Cr averages with the slot it lands in, F is assigned outright.'''
        if not scr:
            return
        self.M_CR[self._k] = 0.5 * (mean_wl(scr, dfs) + self.M_CR[self._k])
        self.M_F[self._k] = mean_wl(sf, dfs)
        self._k = (self._k + 1) % self.H_mem

    def _resize(self, t: float, n_success: int = 0) -> None:
        '''LPSR, int() truncation: the front drops its worst, the top keeps its best.'''
        # the reference resizes on the count this generation has just reached
        n_new = max(self.n_min,
                    int((self.n_min - self.n_init) * self._elapsed(t) + self.n_init))
        if n_new < len(self.front):
            self._remove_worst(n_new)
        # [L-SRTDE.cpp 401-404, RDEx.cpp 634-637] the successes of this generation
        # were written at Popul[n_old + k], but the reference sorts only
        # [0, n_new + k) - the range it recomputes NIndsCurrent to. When the
        # population shrank this generation the tail of that data, the latest
        # successes among it, is never considered for the top population
        window = n_new + n_success
        order = self._order_of(self.pop[:window])
        self.pop[:] = [self.pop[i] for i in order[:n_new]]

    def _remove_worst(self, n_new: int) -> None:
        '''The reference's own truncation, shared with L-SRTDE.'''
        front, mass = remove_worst(self.front, list(self._mass), n_new)
        self.front, self._mass = front, np.asarray(mass, float)
