import numpy as np
from .evolver import Evolver

class CMAESEvolver(Evolver):
    '''(mu/mu_w, lambda)-CMA-ES with optional IPOP-style restarts.'''

    OPERATORS = ()

    def _setup(self) -> None:
        if self.problem.n_obj > 1:
            raise ValueError('CMA-ES supports single-objective problems only.')

        D = self.problem.n_var
        self.D = D
        self.xl = np.asarray(self.problem.xl, float)
        self.xu = np.asarray(self.problem.xu, float)

        self.lambda_ = int(getattr(self, 'lambda_', 4 + int(np.floor(3 * np.log(D)))))
        self.mu = int(getattr(self, 'mu_parents', self.lambda_ // 2))
        if not 1 <= self.mu <= self.lambda_:
            raise ValueError(
                f'mu_parents must be in 1..lambda_ ({self.lambda_}), got {self.mu}.'
            )
        self.damps_rule = getattr(self, 'damps_rule', 'tutorial')
        self.sigma_rule = getattr(self, 'sigma_rule', 'tutorial')

        self.restarts = bool(getattr(self, 'restarts', False))
        self._stagnation = 0
        self._degenerate = 0

        x0 = getattr(self, 'x0', None)
        m0 = np.random.uniform(self.xl, self.xu) if x0 is None else np.asarray(x0, float)
        self._init_state(m0)

        self._count_eval = len(self.pop)

    def _init_state(self, m0: np.ndarray) -> None:
        D, lam, mu = self.D, self.lambda_, self.mu

        w = np.log(lam / 2 + 0.5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)

        self.cc = (4 + self.mueff / D) / (D + 4 + 2 * self.mueff / D)
        self.cs = (self.mueff + 2) / (D + self.mueff + 5)
        self.c1 = 2 / ((D + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1 - self.c1,
            2 * (self.mueff - 2 + 1 / self.mueff) / ((D + 2) ** 2 + self.mueff)
        )
        self.damps = (
            2 * self.mueff / lam + 0.3 + self.cs if self.damps_rule == 'purecma'
            else 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (D + 1)) - 1) + self.cs
        )
        self.chiN = np.sqrt(D) * (1 - 1 / (4 * D) + 1 / (21 * D ** 2))

        self.m = np.clip(np.asarray(m0, float), self.xl, self.xu)
        self.sigma = float(getattr(self, 'sigma0', 0.3 * np.mean(self.xu - self.xl)))
        self.C = np.eye(D)
        self.B = np.eye(D)
        self.Dg = np.ones(D)
        self.invsqrtC = np.eye(D)
        self.ps = np.zeros(D)
        self.pc = np.zeros(D)
        self._eigen_eval = 0
        self._gen = 0
        self._best = np.inf

    def _update_eigen(self) -> None:
        '''Update the eigendecomposition of C once enough evaluations have passed.'''
        gap = self.lambda_ / ((self.c1 + self.cmu) * self.D * 10)
        if self._count_eval - self._eigen_eval <= gap:
            return
        self._eigen_eval = self._count_eval
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        vals, self.B = self._eigh(self.C)
        vals = np.maximum(vals, 1e-20)
        self.Dg = np.sqrt(vals)
        self.invsqrtC = (self.B * (1.0 / self.Dg)) @ self.B.T

    def _eigh(self, C: np.ndarray):
        '''The eigendecomposition of C, falling back to a diagonal matrix if it fails.'''
        if np.all(np.isfinite(C)):
            try:
                return np.linalg.eigh(C)
            except np.linalg.LinAlgError:
                pass
        # M2 can zero entire coordinates, causing C to lose rank and eigh to fail.
        # Thus, we retain the learned variance along each coordinate and drop cross-covariances.
        self._degenerate += 1
        diag = np.diag(np.asarray(C, float))
        diag = np.where(np.isfinite(diag) & (diag > 0), diag, 1.0)
        self.C = np.diag(diag)
        return np.linalg.eigh(self.C)

    def _healthy(self) -> bool:
        '''Return True if the CMA-ES state is finite and sigma is positive.'''
        return (np.isfinite(self.sigma) and self.sigma > 0.0
                and all(np.all(np.isfinite(v))
                        for v in (self.m, self.C, self.ps, self.pc)))

    def _repair_state(self) -> None:
        '''Restart the distribution when the state is unhealthy, keeping the count.'''
        if self._healthy():
            return
        # A degenerate covariance can make invsqrtC, evolution paths, and sigma
        # numerically invalid, causing subsequent evaluations to become NaN.
        # Restart the distribution while preserving the evaluations already spent.
        self._degenerate += 1
        spent = self._count_eval
        self._init_state(np.random.uniform(self.xl, self.xu))
        self._count_eval = spent

    def _sample(self) -> np.ndarray:
        '''Draw lambda offspring, m + sigma B D z.'''
        Z = np.random.randn(self.lambda_, self.D)
        steps = self.sigma * (Z @ (self.B * self.Dg).T)

        self._plans = [None] * self.lambda_
        if getattr(self.problem, 'use_cx_dropout', False):
            for k in range(self.lambda_):
                steps[k] = np.where(self._cx_mask(self.D), steps[k], 0.0)
                self._plans[k] = self._shared

        return np.clip(self.m + steps, self.xl, self.xu)

    def _evaluate_batch(self, X: np.ndarray, dropout: bool, p_ex: float = 0.0, plans=None):
        '''Evaluate a candidate matrix, each row under the mask planned for it if any.'''
        inds = []
        for k, row in enumerate(X):
            ind = self.toolbox.clone(self.pop[0])
            ind[:] = row.tolist()
            if ind.fitness.valid:
                del ind.fitness.values
            inds.append(self._wear_mask(ind, plans[k]) if plans else ind)
        noisy = dropout and self.isindD
        exempt = self._exemptions(inds, p_ex if noisy else 0.0)
        self._set_dropout(False)
        n = self._evalInvalid([i for i, e in zip(inds, exempt) if e])
        self._set_dropout(noisy)
        n += self._evalInvalid([i for i, e in zip(inds, exempt) if not e])
        self._set_dropout(False)
        return inds, n

    def _step(self, t: float) -> int:
        gen_evals = 0
        popD_rate, p_ex = self._rates(t)

        if self.isindD and self.problem.strg == 'expectation':
            self.problem.ref_values = self.m.copy()

        self._update_eigen()
        X = self._sample()

        inds, n = self._evaluate_batch(X, dropout=True, p_ex=p_ex, plans=self._plans)
        gen_evals += n
        f_screen = np.array([float(np.ravel(i.fitness.values)[0]) for i in inds])
        order = self._order_of(inds)

        sel = list(order[:self.mu])
        if self.ispopD and popD_rate > 0:
            prot = [int(k) for k in order[self.mu:] if np.random.rand() < popD_rate]
            prot = prot[:max(0, self.mu - 1)]
            if prot:
                sel = list(order[:self.mu - len(prot)]) + prot
        rank = {int(k): r for r, k in enumerate(order)}
        sel = np.asarray(sorted(sel, key=lambda k: rank[int(k)]), dtype=int)

        if self.isindD:
            stale = np.array([k for k in sel if self._estimated(inds[k])], dtype=int)
            if stale.size:
                conf, n = self._evaluate_batch(X[stale], dropout=False)
                gen_evals += n
                for k, ind in zip(stale, conf):
                    inds[k] = ind
            chosen = [inds[k] for k in sel]
            sel = sel[self._order_of(chosen)]
            f_exact = np.array([float(np.ravel(inds[k].fitness.values)[0]) for k in sel])
            best_now = float(f_exact.min())
        else:
            best_now = float(f_screen[sel].min())

        self._count_eval += gen_evals
        self._gen += 1

        m_old = self.m.copy()
        Y = (X[sel] - m_old) / self.sigma
        y_w = self.w @ Y
        self.m = np.clip(m_old + self.sigma * y_w, self.xl, self.xu)

        self.ps = (1 - self.cs) * self.ps + \
            np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (self.invsqrtC @ y_w)

        hsig = (
            np.linalg.norm(self.ps)
            / np.sqrt(1 - (1 - self.cs) ** (2 * self._gen))
            / self.chiN
        ) < (1.4 + 2 / (self.D + 1))

        self.pc = (1 - self.cc) * self.pc + \
            hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * y_w

        rank_one = np.outer(self.pc, self.pc)
        rank_mu = (Y * self.w[:, None]).T @ Y
        self.C = (
            (1 - self.c1 - self.cmu) * self.C
            + self.c1 * (rank_one + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
            + self.cmu * rank_mu
        )

        if self.sigma_rule == 'purecma':
            self.sigma *= np.exp(
                min(1.0, (self.cs / self.damps)
                    * (float(self.ps @ self.ps) / self.D - 1) / 2)
            )
        else:
            self.sigma *= np.exp(
                (self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1)
            )

        chosen = set(sel.tolist())
        if self.isindD:
            self.pop[:] = [inds[k] for k in sel]
        else:
            self.pop[:] = ([inds[k] for k in sel]
                           + [inds[k] for k in order if k not in chosen])

        self._repair_state()

        if best_now < self._best - 1e-12:
            self._best, self._stagnation = best_now, 0
        else:
            self._stagnation += 1
        if self.restarts and (
            self.sigma * float(self.Dg.max()) < 1e-11
            or self._stagnation > 10 + int(30 * self.D / self.lambda_)
            or float(self.Dg.max() / self.Dg.min()) > 1e7
        ):
            self.lambda_ *= 2
            self.mu = self.lambda_ // 2
            keep = self._count_eval
            self._init_state(np.random.uniform(self.xl, self.xu))
            self._count_eval = keep
            self._stagnation = 0

        return gen_evals
