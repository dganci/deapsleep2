import numpy as np
from .base import SHADEBase
from ._math import as_cdf, mean_wl, pick, randc, rank_weights

class NLSHADERSPEvolver(SHADEBase):

    ARCHIVE_SEMANTICS = ('text', 'pseudocode')

    MEMORY_RULES = ('code', 'paper')

    ARCHIVE_GAIN = ('text', 'code')

    def _setup(self) -> None:
        super()._setup()
        D = self.problem.n_var
        self.H_mem = int(getattr(self, 'H_mem', 20 * D))
        self.M_F = np.full(self.H_mem, float(getattr(self, 'mF_init', 0.2)))
        self.M_CR = np.full(self.H_mem, float(getattr(self, 'mCR_init', 0.2)))
        self._k = 0

        self.c_memory = float(getattr(self, 'c_memory', 0.5))
        self.arc_rate = float(getattr(self, 'arc_rate', 2.1))
        self.kp = float(getattr(self, 'kp', 1.0))
        self.pb_max = float(getattr(self, 'pb_max', 0.4))
        self.pb_min = float(getattr(self, 'pb_min', 0.2))
        self.p_A = float(getattr(self, 'pA_init', 0.5))
        self.cr_to_one = bool(getattr(self, 'cr_to_one', True))

        self.archive_semantics = getattr(self, 'archive_prob_semantics', 'text')
        if self.archive_semantics not in self.ARCHIVE_SEMANTICS:
            raise ValueError(f'archive_prob_semantics must be one of {self.ARCHIVE_SEMANTICS}.')
        self.memory_update = getattr(self, 'memory_update', 'code')
        if self.memory_update not in self.MEMORY_RULES:
            raise ValueError(f'memory_update must be one of {self.MEMORY_RULES}.')
        # the fourth under-determined point. Eq. (14) is written on an
        # improvement and does not say which one; the only executable
        # implementation of this algorithm divides it by the parent's fitness
        # and answers 0.5, not the clip, when no archive trial improved
        self.archive_gain = getattr(self, 'archive_gain', 'text')
        if self.archive_gain not in self.ARCHIVE_GAIN:
            raise ValueError(f'archive_gain must be one of {self.ARCHIVE_GAIN}.')
        self._df_A = self._df_P = 0.0
        self._use_archive = {}

    def _archive_cap(self) -> int:
        return int(round(self.arc_rate * len(self.pop)))

    def _bchm(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
        '''Eq. (4): components outside the box are re-sampled uniformly.'''
        lo = np.asarray(self.problem.xl, float)
        hi = np.asarray(self.problem.xu, float)
        bad = (u < lo) | (u > hi)
        if bad.any():
            u = u.copy()
            u[bad] = np.random.uniform(lo[bad], hi[bad])
        return u


    def _rank_probs(self, n: int) -> np.ndarray:
        '''Eq. (11): R_i = exp(-kp i / NP), i = 1..NP, best first, as a cumulative sum.'''
        if self._probs is None:
            self._probs = as_cdf(rank_weights(self._order, self.kp, first_index=1))
        return self._probs

    def _current_pb(self) -> float:
        '''The released code: pb rises from pb_min to pb_max, 0.2/MaxFEval*NFEval + 0.2.'''
        return self.pb_min + (self.pb_max - self.pb_min) * self._t

    def _cr_b(self) -> float:
        '''LCRI, Eq. (15): 0 for the first half of the run, then linearly to 1.'''
        return max(0.0, 2.0 * self._t - 1.0) if self.cr_to_one else 0.0


    def _sample_params(self, targets):
        '''Sample (F, Cr) per individual, then sort the Cr against the fitness ordering so.'''
        self._F_i = {}
        crs = []
        for i in targets:
            r = np.random.randint(self.H_mem)
            self._F_i[i] = randc(self.M_F[r], 0.1)
            crs.append(float(np.clip(np.random.normal(self.M_CR[r], 0.1), 0.0, 1.0)))

        rank_of = {int(idx): pos for pos, idx in enumerate(self._order)}
        by_rank = sorted(range(len(targets)), key=lambda k: rank_of[targets[k]])
        self._CR_i = {targets[k]: cr for k, cr in zip(by_rank, sorted(crs))}

    def _mutant(self, X: np.ndarray, i: int) -> np.ndarray:
        '''current-to-pbest/1.'''
        n, F = len(X), self._Fi(i)
        k = max(2, int(self._current_pb() * n))
        i_pbest = int(self._order[np.random.randint(k)])

        r1 = np.random.randint(n)
        while r1 == i or r1 == i_pbest:
            r1 = np.random.randint(n)

        draw = np.random.rand()
        use_arc = bool(self.archive) and (
            draw >= self.p_A if self.archive_semantics == 'pseudocode' else draw < self.p_A
        )
        self._use_archive[i] = use_arc
        if use_arc:
            x_r2 = np.asarray(self.archive[np.random.randint(len(self.archive))], float)
        else:
            cdf = self._rank_probs(n)
            r2 = pick(cdf)
            for _ in range(100):
                if r2 not in (i, i_pbest, r1):
                    break
                r2 = pick(cdf)
            x_r2 = X[r2]

        return X[i] + F * (X[i_pbest] - X[i]) + F * (X[r1] - x_r2)

    def _binomial(self, i: int, n_var: int) -> np.ndarray:
        '''Binomial and exponential crossover with probability 0.5 each.'''
        allowed = self._cx_mask(n_var)
        idx = np.where(allowed)[0]

        if np.random.rand() < 0.5:
            cross = (np.random.rand(n_var) < self._cr_b()) & allowed
            cross[np.random.choice(idx)] = True
            return cross

        cross = np.zeros(n_var, dtype=bool)
        start, length, cr = np.random.randint(len(idx)), 1, self._CRi(i)
        while np.random.rand() < cr and length < len(idx):
            length += 1
        cross[idx[(start + np.arange(length)) % len(idx)]] = True
        return cross


    def _record_success(self, i: int, df: float, par=None) -> None:
        '''Split the improvement by donor provenance, for Eq. (14).'''
        if self.archive_gain == 'code' and par is not None:
            base = abs(float(np.ravel(par.fitness.values)[0]))
            df = df / base if base > 0.0 else df
        if self._use_archive.get(i, False):
            self._df_A += df
        else:
            self._df_P += df

    def _update_memory(self, sf, scr, dfs):
        '''The released code assigns MeanWL and writes 0.5 on a barren generation.'''
        if sf:
            new_f, new_cr = mean_wl(sf, dfs, 0.5), mean_wl(scr, dfs, 0.5)
            if self.memory_update == 'paper':
                c = self.c_memory
                new_f = c * self.M_F[self._k] + (1 - c) * new_f
                new_cr = c * self.M_CR[self._k] + (1 - c) * new_cr
            self.M_F[self._k], self.M_CR[self._k] = new_f, new_cr
            self._k = (self._k + 1) % self.H_mem
        elif self.memory_update == 'code':
            self.M_F[self._k] = self.M_CR[self._k] = 0.5
        self._update_pA()

    def _update_pA(self) -> None:
        '''Eq. (14): p_A = (df_A/n_A) / (df_A/n_A + df_P/(1-n_A)), clipped to [0.1, 0.9].'''
        used = list(self._use_archive.values())
        nA = float(np.mean(used)) if used else 0.0
        if 0.0 < nA < 1.0 and (self._df_A + self._df_P) > 0:
            a, b = self._df_A / nA, self._df_P / (1.0 - nA)
            if a + b > 0:
                self.p_A = float(np.clip(a / (a + b), 0.1, 0.9))
            if self.archive_gain == 'code' and self._df_A == 0.0:
                self.p_A = 0.5
        self._df_A = self._df_P = 0.0

    def _target_size(self, t: float) -> int:
        '''Eq. (13), non-linear PSR: N = round((N_min - N_max) t^(1-t) + N_max).'''
        return int(round((self.n_min - self.n_init) * (t ** (1.0 - t)) + self.n_init))
