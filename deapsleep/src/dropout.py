import random
import warnings
import numpy as np
from pymoo.core.problem import Problem, ElementwiseProblem
from deap import algorithms
from math import comb

class PopulationDropout:
    '''
    Population-level dropout: temporarily removes a fraction of individuals from the evolutionary
    process, and restores it and the end of each cycle according to a pre-defined strategy.
    '''

    def __init__(self, strategy: int = 1, rate: float = 0.0):
        self.strategy = strategy
        self.rate = rate

    def apply(self, population):
        '''Split the population into non-dropped and dropped individuals.'''
        self.ori_pop = population
        nd, d = [], []
        for ind in population:
            (nd if random.random() >= self.rate else d).append(ind)
        self.nondropped, self.dropped = nd, d

    def restore(self, offspring, toolbox, survive=None):
        '''Restore dropped individuals according to the chosen strategy.'''
        if self.strategy == 1:
            return list(offspring) + self.dropped
        
        if survive is None: # then use toolbox.select; this may distrupt niching with NSGA3
            def survive(pop, off):
                return toolbox.select(list(off) + list(pop), len(pop))

        if self.strategy == 2:
            selected = survive(self.nondropped, offspring)
            return [toolbox.clone(ind) for ind in selected] + self.dropped
        
        if self.strategy == 3:
            selected = survive(self.ori_pop, offspring)
            return [toolbox.clone(ind) for ind in selected]
        raise ValueError(f'Unknown dropout replacement strategy: {self.strategy}')


class IndividualDropout(Problem):
    '''Wraps a pymoo problem to evaluate individuals under variable-level dropout.'''

    STRATEGIES = (
        'remove', 'substitute', 'expectation',
        'bit_rearrange', 'permute', 'permute_tsp'
    )

    CORRECTABLE = ('remove', 'substitute')
    ZERO_TOL = 1e-6

    def __init__(self, problem: Problem, strg: str = 'substitute',
                 ipw: bool = True, f_bias: float = 0.0, is_permutation: bool = False):
        super().__init__(
            n_var=problem.n_var,
            n_obj=problem.n_obj,
            n_ieq_constr=problem.n_ieq_constr,
            n_eq_constr=problem.n_eq_constr,
            xl=problem.xl,
            xu=problem.xu,
            vtype=problem.vtype
        )
        if strg not in self.STRATEGIES:
            raise ValueError(
                f"Invalid individual dropout strategy '{strg}'. "
                f"Accepted: {', '.join(self.STRATEGIES)}."
            )
        self.problem = problem
        self.strg = strg
        self._elementwise = isinstance(problem, ElementwiseProblem)
        self.use_dropout = False
        self.rate = 0.0
        self.ref_values = None
        self._prepare_done = False
        self.extra_evals = 0

        self.ipw = bool(ipw)
        if self.ipw and self.n_obj > 1:
            warnings.warn(
                f'indD_ipw=True scales all {self.n_obj} objectives by one '
                f'factor, which is right only if each is a sum over the '
                f'coordinates. Set indD_ipw=False.', stacklevel=2)
        if self.ipw and strg not in self.CORRECTABLE:
            warnings.warn(
                f"indD_ipw=True has no effect with indD_strg='{strg}': only "
                f'{" and ".join(self.CORRECTABLE)} leave a keep-share to divide '
                f'by. Set indD_ipw=False, or one of those two.', stacklevel=2)
        self.f_bias = float(f_bias)

        self.use_cx_dropout = False
        #: Set per individual when M2 shares M1's mask; None means draw one.
        self.pinned_mask = None
        self.cx_rate = 0.0
        self.cx_from_eval = False
        self.is_permutation = bool(is_permutation)

        if strg == 'remove':
            self._check_removable()

    def _check_removable(self) -> None:
        '''"remove" evaluates the problem on a shorter vector.'''
        n = self.problem.n_var
        original = n
        try:
            self.problem.n_var = max(1, n - 1)
            out = {}
            self._eval_inner(np.zeros((1, max(1, n - 1))), out)
            self.extra_evals += 1
        except Exception as exc:                                  
            raise ValueError(
                f"indD_strg='remove' cannot be used on "
                f'{type(self.problem).__name__}: evaluating {n - 1} of {n} '
                f'variables raises {type(exc).__name__}. Use '
                "indD_strg='expectation' with indD_ipw: false.") from None
        finally:
            self.problem.n_var = original

    def _eval_inner(self, X, out, *args, **kwargs):
        '''Evaluate on the wrapped problem.'''
        if self._elementwise:
            res = self.problem.evaluate(np.asarray(X), return_as_dictionary=True)
            out.update(res)
        else:
            self.problem._evaluate(X, out, *args, **kwargs)

    MIN_KEEP = 2

    def _generate_mask(self, min_keep: int = MIN_KEEP) -> np.ndarray:
        '''Generate a random keep-mask with at least min_keep active variables.'''
        mask = np.random.rand(self.n_var) >= self.rate
        missing = min(min_keep, self.n_var) - int(mask.sum())
        if missing > 0:
            extra = np.random.choice(np.where(~mask)[0], missing, replace=False)
            mask[extra] = True
        return mask

    def keep_probability(self, min_keep: int = MIN_KEEP) -> float:
        '''The probability that a given variable survives _generate_mask.'''
        n = int(self.n_var)
        k = min(int(min_keep), n)
        if k >= n:
            return 1.0
        r = float(self.rate)
        q = 1.0 - r
        repaired = sum(comb(n - 1, j) * q ** j * r ** (n - 1 - j) * (k - j) / (n - j)
                       for j in range(k))
        return q + r * repaired

    def can_drop(self) -> bool:
        '''False on a problem no larger than what every mask keeps: IDrop is then its baseline.'''
        return int(self.n_var) > self.MIN_KEEP

    def _active(self, ind):
        '''The evaluation mask of this individual, when M2 is riding on M1.'''
        if not self.cx_from_eval:
            return None
        m = getattr(ind, 'dropped_mask', None)
        return None if m is None else np.asarray(m, bool)

    def _cx_mask(self, min_keep: int = 1) -> np.ndarray:
        '''Generate a keep-mask for M2 (variation-level dropout).'''
        mask = np.random.rand(self.n_var) >= self.cx_rate
        missing = min(min_keep, self.n_var) - int(mask.sum())
        if missing > 0:
            extra = np.random.choice(np.where(~mask)[0], missing, replace=False)
            mask[extra] = True
        return mask

    def _prepare(self, x) -> None:
        '''One-off scan for the "substitute" strategy.'''
        x = np.asarray(x).reshape(-1)
        crits = []
        for i in range(self.problem.n_var):
            x_tmp = x.copy()
            x_tmp[i] = 0
            tmp_out = {'F': None, 'G': None, 'H': None}
            self._eval_inner(x_tmp.reshape(1, -1), tmp_out)
            if np.all(np.abs(np.asarray(tmp_out['F'])) < self.ZERO_TOL):
                crits.append(i)
        self._critical_idxs = set(crits)
        self._prepare_done = True
        self.extra_evals += self.problem.n_var

    def substitution_vector(self, x) -> np.ndarray:
        '''The 0/1 value the "substitute" strategy fills a dropped variable with.'''
        if not self._prepare_done:
            self._prepare(x)
        sub = np.zeros(self.problem.n_var, dtype=int)
        sub[np.fromiter(sorted(self._critical_idxs), dtype=int)] = 1
        return sub

    def pending_extra(self) -> int:
        '''Objective calls this wrapper is about to make on its own account.'''
        extra = int(self.extra_evals)
        if (self.strg == 'substitute' and self.use_dropout
                and not self._prepare_done):
            extra += int(self.problem.n_var)
        return extra

    def _evaluate(self, x, out, *args, **kwargs):
        '''Dropout-aware evaluation.'''
        if not self.use_dropout:
            self._eval_inner(x, out, *args, **kwargs)
            return out

        if np.atleast_2d(x).shape[0] != 1:
            raise ValueError(
                'IndividualDropout evaluates one point at a time - the mask it '
                f'hands back belongs to that point - and got '
                f'{np.atleast_2d(x).shape[0]} rows.')

        mask = (self._generate_mask() if self.pinned_mask is None
                else np.asarray(self.pinned_mask, bool))
        dropped = np.where(~mask)[0]

        if self.strg == 'remove':
            ori_n_var = self.problem.n_var
            try:
                self.problem.n_var = int(mask.sum())
                self._eval_inner(x[:, mask], out, *args, **kwargs)
            finally:
                self.problem.n_var = ori_n_var

        else:
            sub_x = np.array(x, copy=True).reshape(-1)

            if self.strg == 'substitute':
                sub_x[dropped] = self.substitution_vector(sub_x)[dropped]

            elif self.strg == 'expectation':
                ref = self.ref_values
                if ref is None:
                    ref = (np.asarray(self.xl) + np.asarray(self.xu)) / 2.0
                sub_x[dropped] = np.asarray(ref, dtype=sub_x.dtype).reshape(-1)[dropped]

            elif self.strg == 'bit_rearrange':
                sub_x[dropped] = np.random.randint(0, 2, size=dropped.size)

            else:
                idxs = dropped
                if self.strg == 'permute_tsp':
                    idxs = idxs[idxs != 0]
                if idxs.size > 1:
                    sub_x[idxs] = np.random.permutation(sub_x[idxs])

            self._eval_inner(sub_x.reshape(1, -1), out, *args, **kwargs)

        out['mask'] = mask.astype(int).tolist()

        if self.ipw and self.strg in self.CORRECTABLE:
            F = np.asarray(out['F'], dtype=float)
            out['F'] = (F - self.f_bias) / self.keep_probability() + self.f_bias

        return out

    def varAnd(self, pop, toolbox, cxpb, mutpb):
        '''M2: variation (crossover + mutation) restricted to a random subspace of variables.'''
        if not self.use_cx_dropout or self.is_permutation or self.strg.startswith('permute'):
            return algorithms.varAnd(pop, toolbox, cxpb, mutpb)

        orig_m = toolbox.mate
        orig_u = toolbox.mutate

        def sel_mate(ind1, ind2):
            '''Crossover acting only on the variables the mask keeps.'''
            m1, m2 = self._active(ind1), self._active(ind2)
            idxs = np.where(m1 & m2 if m1 is not None and m2 is not None
                            else self._cx_mask())[0]
            c1, c2 = orig_m(toolbox.clone(ind1), toolbox.clone(ind2))
            for i in idxs:
                ind1[i], ind2[i] = c1[i], c2[i]
            del ind1.fitness.values, ind2.fitness.values
            return ind1, ind2

        def sel_mut(ind):
            '''Mutation acting only on the variables the mask keeps.'''
            m = self._active(ind)
            idxs = np.where(m if m is not None else self._cx_mask())[0]

            (mu,) = orig_u(toolbox.clone(ind))
            for i in idxs:
                ind[i] = mu[i]
            del ind.fitness.values
            return ind,

        toolbox.mate = sel_mate
        toolbox.mutate = sel_mut
        try:
            offspring = algorithms.varAnd(pop, toolbox, cxpb, mutpb)
        finally:
            toolbox.mate = orig_m
            toolbox.mutate = orig_u

        return offspring
