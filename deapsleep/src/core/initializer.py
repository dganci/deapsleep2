import random
from warnings import warn
from deap import base, creator, tools

class Initializer:
    '''A class for initializing a population of individuals, based on predefined parameters.'''

    CARRIED = ('dropped_mask', 'constraints', 'violation', 'f_raw')

    def __init__(self, *args, **kwargs):
        self.args = args
        self.__dict__.update(kwargs)
        self.toolbox = base.Toolbox()
        self._defineInd()
        self._generateInd()
        self._generatePop()
        self.toolbox.register('clone', self._clone)

    def _clone(self, ind):
        '''Clone an individual, carrying over additional attributes.'''
        new = self.container(ind)
        if ind.fitness.valid:
            new.fitness.values = ind.fitness.values
        for a in self.CARRIED:
            v = getattr(ind, a, None)
            if v is not None:
                setattr(new, a, v)
        return new

    def _defineInd(self) -> None:
        '''Shapes an individual, based on given parameters.'''
        if getattr(self, 'is_permutation', False):
            if self.ind_type is not list:
                warn(
                    "\nIndividual type changed to 'list' \
                       because permutation encoding is being used.\n"
                    )
                self.ind_type = list
        
        for cls in ['Fitness', 'Individual']:
            if hasattr(creator, cls):
                delattr(creator, cls)

        creator.create(
            'Fitness',
            base.Fitness,
            weights=self.weights
            )
        self.fitness = creator.Fitness

        creator.create('Individual', self.ind_type, fitness=self.fitness)
        self.container = creator.Individual

    def _generateInd(self) -> None:
        '''Generates an individual based on previous definition.'''
        if getattr(self, 'is_permutation', False):
            if not hasattr(self, 'n_var') or self.n_var is None:
                raise ValueError(
                    '\nFor permutation problems, the number of variables \
                       must be specified in the initializer parameters.\n'
                    )
            self.toolbox.register(
                'individual',
                tools.initIterate,
                self.container,
                lambda: random.sample(range(self.n_var), self.n_var)
            )
        else:
            attr_gen = []
            for i, (name, func, *bounds) in enumerate(self.args):
                gen_name = f'{name}_{i}'
                self.toolbox.register(gen_name, func, *bounds)
                attr_gen.append(getattr(self.toolbox, gen_name))
                
            self.toolbox.register(
                'individual',
                tools.initCycle,
                self.container,
                attr_gen,
                1
                )

    def _generatePop(self) -> None:
        '''Generate a population by calling _generateInd pop_size times.'''
        self.toolbox.register(
            'population',
            tools.initRepeat,
            self.pop_type,
            self.toolbox.individual,
            self.pop_size
            )
