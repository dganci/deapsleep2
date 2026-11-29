import random
from deap.tools import sortNondominated
from deap.tools.emo import assignCrowdingDist

def selCrowdedTournament(individuals, k):
    '''Deb et al.'s binary tournament: the lower front wins, then the larger crowding distance.'''
    rank = {}
    for r, front in enumerate(sortNondominated(individuals, len(individuals))):
        assignCrowdingDist(front)
        for ind in front:
            rank[id(ind)] = r

    def winner(a, b):
        if rank[id(a)] != rank[id(b)]:
            return a if rank[id(a)] < rank[id(b)] else b
        if a.fitness.crowding_dist != b.fitness.crowding_dist:
            return a if a.fitness.crowding_dist > b.fitness.crowding_dist else b
        return random.choice((a, b))

    return [winner(*random.sample(individuals, 2)) for _ in range(k)]
