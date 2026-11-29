from deap.tools import selBest, selWorst, selNSGA2, selNSGA3
import random

OPERATORS = (
    'elitism', 'generational', 'mu_plus_lambda', 'mu_plus_lambda_nsga2',
    'mu_plus_lambda_nsga3', 'mu_comma_lambda', 'steady_state', 'random_replacement'
    )

def elitism(pop, offspring, frac=0.1):
    '''Reinserts parent elites into the offspring by replacing the worst individuals.'''
    n_elites = max(1, int(len(pop) * frac))
    elites = selBest(pop, n_elites)
    survivors = selBest(offspring, len(pop) - n_elites)
    return survivors + elites

def generational(pop, offspring) -> list:
    '''Replaces the entire parent population with the new offspring.'''
    if len(pop) != len(offspring):
        raise ValueError(
            f'generational replacement returns the offspring as the whole next '
            f'population, so there must be as many of them as there are parents: '
            f'{len(offspring)} offspring against {len(pop)} parents.')
    pop = offspring[:]
    return pop

def mu_plus_lambda(pop, offspring) -> list:
    '''(μ + λ): select the best μ from parents and offspring.'''
    combined = pop + offspring
    pop = selBest(combined, len(pop))
    return pop

def mu_plus_lambda_nsga2(pop, offspring, nd='standard') -> list:
    combined = pop + offspring
    pop = selNSGA2(combined, len(pop), nd=nd)
    return pop

def mu_plus_lambda_nsga3(pop, offspring, ref_points, nd='log') -> list:
    '''(μ + λ) with NSGA-III niching against a fixed set of reference points.'''
    combined = pop + offspring
    return selNSGA3(combined, len(pop), ref_points, nd=nd)

def mu_comma_lambda(pop, offspring) -> list:
    '''(μ, λ): select the best μ individuals from offspring only.'''
    pop = selBest(offspring, len(pop))
    return pop

def steady_state(pop, offspring, k=1) -> list:
    '''Iteratively replaces the worst individuals in the population with each new offspring.'''
    pop = pop[:]
    for child in offspring:
        worst = selWorst(pop, k)[-1] 
        idx = pop.index(worst)
        pop[idx] = child
    return pop

def random_replacement(pop, offspring) -> list:
    '''Replaces random members of the current population with new offspring.'''
    pop = pop[:]
    slots = random.sample(range(len(pop)), len(offspring))
    for slot, child in zip(slots, offspring):
        pop[slot] = child
    return pop