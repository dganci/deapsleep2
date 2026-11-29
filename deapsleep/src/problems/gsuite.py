import numpy as np
from pymoo.problems.single.g import G12 as PymooG12

CENTRES = np.arange(1.0, 10.0)

class G12(PymooG12):
    '''pymoo's G12, with its constraint read off the grid instead of 729 loops.'''

    def _evaluate(self, x, out, *args, **kwargs):
        x = np.atleast_2d(x)
        f = -1 + 0.01 * ((x[:, 0] - 5) ** 2 + (x[:, 1] - 5) ** 2 + (x[:, 2] - 5) ** 2)
        # the 729 centres are nine per axis crossed, so the nearest is the nearest
        # on each axis; summed in pymoo's order, the minimum is the same bits
        d = ((x[:, :, None] - CENTRES) ** 2).min(axis=2)
        out['F'] = f
        out['G'] = d[:, 0] + d[:, 1] + d[:, 2] - 0.0625

def g12(n_var=None):
    '''CEC2006 g12, as the configuration layer builds it.'''
    return G12()
