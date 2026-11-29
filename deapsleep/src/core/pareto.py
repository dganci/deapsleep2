from bisect import bisect_right

import numpy as np
from deap.tools import ParetoFront

class ParetoArchive(ParetoFront):
    '''DEAP's ParetoFront, with its scan over the front done in one numpy pass.'''

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._w = None

    def insert(self, item):
        '''Insert as DEAP does, keeping a row of weighted values beside each member.'''
        at = len(self) - bisect_right(self.keys, item.fitness)
        super().insert(item)
        row = np.asarray(item.fitness.wvalues, float)[None, :]
        self._w = row if self._w is None else np.insert(self._w, at, row, axis=0)

    def remove(self, index):
        '''Remove as DEAP does, and its row with it.'''
        super().remove(index)
        self._w = np.delete(self._w, index, axis=0)

    def clear(self):
        '''Empty the front and the rows.'''
        super().clear()
        self._w = None

    def update(self, population):
        '''DEAP's update, the same members in the same order.'''
        for ind in population:
            # the front holds no two members where one dominates the other, so for
            # one newcomer being dominated, having a twin and dominating members
            # exclude each other, and the order DEAP meets them in decides nothing
            if len(self):
                w = np.asarray(ind.fitness.wvalues, float)
                W = self._w
                if np.any((W >= w).all(1) & (W > w).any(1)):
                    continue
                twins = np.flatnonzero((W == w).all(1))
                if any(self.similar(ind, self[int(i)]) for i in twins):
                    continue
                for i in np.flatnonzero((w >= W).all(1) & (w > W).any(1))[::-1]:
                    self.remove(int(i))
            self.insert(ind)
