import numpy as np
from deap import algorithms
from deapsleep.src.core import repair as rp
from deapsleep.src.core import replacement
from deapsleep.src.core import refpoints
from deapsleep.src.core.evolver import Evolver
from deapsleep.src.dropout import PopulationDropout
from functools import partial

class GAEvolver(Evolver):

    CUTTING_CROSSOVERS = (
        'cxOnePoint', 'cxTwoPoint', 'cxUniform', 'cxOrdered',
        'cxPartialyMatched', 'cxUniformPartialyMatched', 'cxMessyOnePoint'
        )

    def _setup(self) -> None:
        '''Check the operators and prepare population-level dropout.'''
        if not hasattr(self, 'replacement_operator'):
            raise ValueError(
                f'No replacement operator was set. Choose one of: '
                f"{', '.join(replacement.OPERATORS)}.")
        if self.replacement_operator not in replacement.OPERATORS:
            raise ValueError(
                f"Unknown replacement operator '{self.replacement_operator}'. "
                f"Choose from: {', '.join(replacement.OPERATORS)}.")

        mate = str(getattr(self, 'mate', ''))
        if self.problem.n_var < 2 and mate in self.CUTTING_CROSSOVERS:
            raise ValueError(
                f"'{mate}' cuts the genome in two and the problem has "
                f'{self.problem.n_var} variable. Use cxSimulatedBinaryBounded '
                f'or cxBlend.')

        if self.ispopD:
            self.popdrop = PopulationDropout(strategy=getattr(self, 'popD_strg', 1))

    def _crowd(self, population) -> None:
        '''Assign crowding distances when using "selTournamentDCD".'''
        if str(getattr(self, 'select', '')) != 'selTournamentDCD' or not population:
            return
        if len(population) % 4: # selTournamentDCD draws 4 at a time
            raise ValueError(
                f'selTournamentDCD draws four at a time and was given '
                f'{len(population)}, not a multiple of four. Use selNSGA2 '
                f'with PDrop.')
        if not hasattr(population[0].fitness, 'crowding_dist'):
            replacement.selNSGA2(population, len(population))

    def _survival(self):
        '''Return a configured replacement operator.'''
        func = getattr(replacement, self.replacement_operator)
        if hasattr(self, 'nd'):
            func = partial(func, nd=self.nd)
        if self.replacement_operator.endswith('nsga3'):
            func = partial(func, ref_points=self._reference_points())
        return func

    def _reference_points(self):
        '''NSGA-III reference points (Das & Dennis, 1998), built once per run.'''
        held = getattr(self, '_ref_points', None)
        if held is None:
            held = refpoints.lattice(int(self.problem.n_obj), len(self.pop))
            self._ref_points = held
        return held

    def _bound(self, offspring) -> None:
        '''Repair offspring outside the variable bounds by resampling invalid coordinates.'''
        lo = np.asarray(self.problem.xl, float)
        hi = np.asarray(self.problem.xu, float)
        for ind in offspring:
            x = np.asarray(ind, float)
            bad = (x < lo) | (x > hi)
            if bad.any():
                x[bad] = np.random.uniform(lo[bad], hi[bad])
                ind[:] = x.tolist() if self.problem.vtype is float else x.astype(int).tolist()
                del ind.fitness.values

    def _debify(self, inds) -> None:
        '''Apply Deb's parameter-less penalty to infeasible fitness values.'''
        if not self.constrained or self.constraint_handling != 'deb':
            return
        vals = [(i, self._viol(i)) for i in inds if i.fitness.valid]
        n = self.n_obj
        feas = np.array([np.ravel(i.f_raw)[:n] for i, v in vals if v <= 0.0])
        worst = feas.max(axis=0) if len(feas) else np.zeros(n)
        for ind, v in vals:
            ind.fitness.values = tuple(worst + v) if v > 0.0 else tuple(
                float(x) for x in np.ravel(ind.f_raw)[:n])

    def _estimate(self, population, p_ex: float) -> int:
        '''Evaluate under individual dropout, refreshing the reference values.'''
        if self.problem.strg == 'expectation':
            self.problem.ref_values = np.mean(np.asarray(population, float), axis=0)
        self._set_dropout(True)
        for ind in population:
            if p_ex > 0.0 and np.random.rand() < p_ex:
                ind.dropped_mask = np.ones(self.problem.n_var, dtype=bool)
            elif ind.fitness.valid:
                del ind.fitness.values
        return self._evalInvalid(population)

    def _vary(self, selected):
        '''Apply cx and mut., then repair out-of-bounds offspring.'''
        source = self.problem if (self.isindD or self.iscxD) else algorithms
        offspring = source.varAnd(selected, self.toolbox, self.cxpb, self.mutpb)

        if self.problem.vtype is not object and not getattr(self, 'is_permutation', False):
            self._bound(offspring)
        if hasattr(self, 'after_variation_repair'):
            repair = getattr(rp, self.after_variation_repair, None)
            if repair is None:
                raise ValueError(f'Unknown repair function: {self.after_variation_repair}')
            for ind in offspring:
                repair(ind)
        return offspring

    def _step(self, t: float) -> int:
        '''One generation: (dropout) evaluation, selection, variation, replacement.'''
        gen_evals = 0
        popD_rate, p_ex = self._rates(t)

        if self.ispopD:
            self.popdrop.rate = popD_rate
            self.popdrop.apply(self.pop)
        population = [self.toolbox.clone(i) for i in
                      (self.popdrop.nondropped if self.ispopD else self.pop)]

        if self.isindD:
            gen_evals += self._estimate(population, p_ex)

        self._debify(population)
        self._crowd(population)
        selected = [self.toolbox.clone(i)
                    for i in self.toolbox.select(population, len(population))]
        offspring = self._vary(selected)

        if self.isindD:
            self._set_dropout(False)
            for ind in offspring:
                if ind.fitness.valid and self._estimated(ind):
                    del ind.fitness.values
        gen_evals += self._evalInvalid(offspring)
        self._debify(list(self.pop) + list(offspring))

        if self.ispopD:
            self.pop = self.popdrop.restore(offspring, self.toolbox,
                                            survive=self._survival())
        else:
            self.pop[:] = self._survival()(self.pop, offspring)

        return gen_evals
