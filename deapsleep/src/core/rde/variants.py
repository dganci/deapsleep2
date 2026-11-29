from .base import RDEBase

class RDExEvolver(RDEBase):
    '''RDEx-SOP - Tao et al., CEC 2025 winner of the bound-constrained SO track.'''

    DEFAULTS = {
        'eb_early_frac': 0.7,
        'p_perturb': 0.4,        # RDEx.cpp; the paper reads 0.1
        'eb_gate_scaled': False,  # RDEx.cpp divides two ints: the factor is 1
    }

class RDE26Evolver(RDEBase):
    '''RDE26-SOP - Tao et al., CEC 2026 winner of the same track.'''

    DEFAULTS = {
        'eb_early_frac': 0.6,
        'p_perturb': 0.02,
        'eb_gate_scaled': True,  # rdex_sop.cpp casts both to double
    }
