import inspect
import warnings
import numpy as np
from collections.abc import Iterable
from deap import tools
from deap.base import Toolbox
from deap.tools import HallOfFame, Logbook, ParetoFront
from deapsleep.src.dropout import IndividualDropout
from deapsleep.src.metrics.exploration import dimension_wise_diversity
from deapsleep.src.core import mating
from deapsleep.src.core.pareto import ParetoArchive
from deapsleep.src.core._evolver_budget import BudgetMixin
from deapsleep.src.core._evolver_constraints import ConstraintMixin
from deapsleep.src.core._evolver_rates import RateMixin
from deapsleep.src.core._evolver_evaluate import EvaluationMixin

class Evolver(RateMixin, BudgetMixin, ConstraintMixin, EvaluationMixin):
    '''A class for DEAP-based optimization.'''

    OPERATORS = ('mate', 'mutate', 'select')

    # the archive keeps the best solutions when they are accepted, 
    # even if they are later removed from the population.
    _archive = None

    #: How M2 gets its subspace when it rides on M1: a mask of its own, or the
    #: one the scoring reads. Every host honours both.
    CX_MODES = ('independent', 'shared')
    cx_mode = 'independent'

    def __init__(self, toolbox: Toolbox, **kwargs):
        self.toolbox = toolbox
        self.__dict__.update(kwargs)

        self.constrained = bool(getattr(self.problem, 'n_ieq_constr', 0)
                                or getattr(self.problem, 'n_eq_constr', 0))
        self.constraint_handling = getattr(self, 'constraint_handling', 'deb')
        if self.constraint_handling not in ('deb', 'penalty'):
            raise ValueError("constraint_handling must be 'deb' or 'penalty'.")
        self._eps0 = 0.0
        self._seen_feasible = False
        self._infeasible: list = []
        self.grad_repair = float(getattr(self, 'grad_repair', 0.0))
        self.grad_steps = int(getattr(self, 'grad_steps', 2))
        self._raw = self.problem
        for flag in ('ispopD', 'isindD', 'iscxD',
                     'ispopD_ann', 'isindD_ann', 'iscxD_ann'):
            setattr(self, flag, False)

        self.toolbox.register('evaluate', self._evaluate)

        for alias in self.OPERATORS:
            op = getattr(self, alias)
            try:
                self._addOperator(
                    alias,
                    getattr(tools, op, None) or getattr(mating, op)
                )
            except AttributeError as e:
                raise ValueError(f'Unknown operator: {op}') from e

    def _addOperator(self, opname: str, opfunc: callable) -> None:
        '''Registers an evolutionary operator.'''
        OP_PARAM_MAPPING = {
            'mate': {'eta_cx': 'eta'},
            'mutate': {'eta_mut': 'eta'}
        }
        param_map = OP_PARAM_MAPPING.get(opname, {})

        try:
            sig = inspect.signature(opfunc)
            kwargs = {}
            for param in sig.parameters:
                if param == 'individual':
                    continue
                if param == 'low':
                    kwargs['low'] = self.problem.xl.tolist()
                    continue
                elif param == 'up':
                    kwargs['up'] = self.problem.xu.tolist()
                    continue
                attr_name = next((src for src, dest in param_map.items() if dest == param), param)
                if hasattr(self, attr_name):
                    kwargs[param] = getattr(self, attr_name)
            self.toolbox.register(opname, opfunc, **kwargs)
        except AttributeError as e:
            raise ValueError(f'Missing parameter for {opname}: {e}') from e

    def _addStats(self) -> None:
        '''Registers statistics to be computed at fitnesses level.'''
        self.stats = tools.Statistics(key=lambda ind: ind.fitness.values)
        for name, func in self.statparams.items():
            self.stats.register(name, func, axis=0)

    def _setup(self) -> None:
        '''Algorithm-specific checks and initialization, run once before the evolution loop.'''

    def _step(self, t: float) -> int:
        '''Perform one generation at elapsed horizon fraction t and return the number of.'''
        raise NotImplementedError

    def _evolve(self, archive: HallOfFame | ParetoFront
                ) -> tuple[Logbook, HallOfFame | ParetoFront]:
        
        self._archive = archive
        if not (getattr(self, 'budget', None) or hasattr(self, 'ngen')):
            raise ValueError(
                'Either an evaluation budget or a number of generations must be set'
                'using --budget [budget] or --ngen [ngen].'
                )

        if hasattr(self, 'save_pop') and self.save_pop:
            to_save_pop = []
        else:
            to_save_pop = None
        log_div = bool(getattr(self, 'log_div', False))

        def _on(name):
            r = getattr(self, name, None)
            return bool(r) if not isinstance(r, Iterable) else any(float(v) for v in r)

        self.ispopD = _on('popD_rate')
        self.ispopD_ann = self.ispopD and isinstance(self.popD_rate, Iterable)
        self.isindD = _on('indD_rate')
        self.isindD_ann = self.isindD and isinstance(self.indD_rate, Iterable)
        self.iscxD = _on('cxD_rate')
        self.iscxD_ann = self.iscxD and isinstance(self.cxD_rate, Iterable)
        self.cx_mode = getattr(self, 'indD_cx_mode', 'independent')
        if self.cx_mode not in self.CX_MODES:
            raise ValueError(f'indD_cx_mode must be one of {self.CX_MODES}.')

        self.pop = self.toolbox.population()
        self._addStats()
        logbook = Logbook()
        logbook.header = ['gen', 'evals', 'nevals'] + self.stats.fields
        if log_div:
            logbook.header.append('div')

        if to_save_pop is not None:
            to_save_pop.append(self.pop.copy())

        if self.isindD or self.iscxD:
            self.problem = IndividualDropout(
                self.problem,
                strg=getattr(self, 'indD_strg', 'substitute'),
                ipw=getattr(self, 'indD_ipw', True),
                f_bias=getattr(self, 'f_bias', 0.0),
                is_permutation=bool(getattr(self, 'is_permutation', False))
            )
            if self.isindD and not self.problem.can_drop():
                warnings.warn(
                    f'IDrop has nothing to drop: the problem has {self.problem.n_var} '
                    f'variables and every mask keeps {IndividualDropout.MIN_KEEP}, so '
                    'this run is its own baseline. The campaign does not write such '
                    'cells; campaign/manifest/skipped.txt lists them.',
                    RuntimeWarning, stacklevel=2)

        self.problem.use_dropout = False
        self._raw = getattr(self.problem, 'problem', self.problem)
        self._setup()

        self._fe = 0
        if getattr(self, 'budget', None) and int(self.budget) < len(self.pop):
            warnings.warn(
                f'budget {int(self.budget)} is smaller than the population '
                f'{len(self.pop)}: part of the initial population will not be '
                'evaluated. Every CEC protocol sets MaxFES well above it.',
                RuntimeWarning, stacklevel=2)

        self.nevals = self._evalInvalid(self.pop)
        if self.constrained and getattr(self, 'grad_init', False):
            steps, self.grad_steps = self.grad_steps, int(getattr(self, 'grad_init_steps', 30))
            cap = self._fe + (0.2 * self.budget if getattr(self, 'budget', None)
                              else float('inf'))
            for ind in self.pop:
                if self._fe >= cap:
                    break
                self.nevals += self._grad_repair(ind)
            self.nevals += self._evalInvalid(self.pop)
            self.grad_steps = steps
        if self.constrained and getattr(self, 'eps_level', False):
            theta = float(getattr(self, 'eps_theta', 0.2))
            self._eps0 = float(np.quantile([self._viol(i) for i in self.pop], theta))
        record = self.stats.compile(self._scored())
        if log_div:
            record['div'] = dimension_wise_diversity(self.pop)
        logbook.record(gen=0, evals=self.nevals, nevals=self.nevals, **record)
        self._update_archive(archive, self.pop)

        gen = 0
        while not self._stop(gen + 1):
            gen += 1
            gen_evals = self._step(self._progress(gen))

            self._update_archive(archive, self.pop)
            self.nevals += gen_evals
            scored = self._scored()
            if scored:
                record = self.stats.compile(scored)
                if log_div:
                    record['div'] = dimension_wise_diversity(self.pop)
                logbook.record(gen=gen, evals=gen_evals, nevals=self.nevals,
                               **record)
                if to_save_pop is not None:
                    to_save_pop.append(self.pop.copy())

        if len(logbook) and logbook[-1]['nevals'] < self.nevals:
            logbook[-1]['evals'] += self.nevals - logbook[-1]['nevals']
            logbook[-1]['nevals'] = self.nevals

        archive = self._reported_archive(archive)
        if to_save_pop is not None:
            return logbook, archive, to_save_pop
        else:
            return logbook, archive

    def soo(self) -> tuple[Logbook, HallOfFame]:
        '''Call the _evolve method using an HallOfFame instance.'''
        hof = tools.HallOfFame(self.hof)
        return self._evolve(hof)

    def moo(self) -> tuple[Logbook, ParetoFront]:
        '''Call the _evolve method using a ParetoFront instance.'''
        pareto = ParetoArchive()
        return self._evolve(pareto)