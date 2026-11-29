from .repair import repair_start_from_zero
from .evolver import Evolver
from .ga import GAEvolver
from .screening import ScreeningMixin
from .de import DEEvolver
from .shade import SHADEBase, LSHADEEvolver, NLSHADERSPEvolver, LSRTDEEvolver
from .rde import RDEBase, RDExEvolver, RDE26Evolver
from .cmaes import CMAESEvolver
from .initializer import Initializer
from .popsize import POPSIZE, popsize
from . import replacement

EVOLVERS = {
    'ga': GAEvolver,
    'de': DEEvolver,
    'lshade': LSHADEEvolver,
    'nlshade-rsp': NLSHADERSPEvolver,
    'lsrtde': LSRTDEEvolver,
    'rdex': RDExEvolver,
    'rde26': RDE26Evolver,
    'cmaes': CMAESEvolver,
}

__all__ = [
    'Evolver', 'GAEvolver', 'ScreeningMixin', 'DEEvolver', 'SHADEBase',
    'LSHADEEvolver', 'NLSHADERSPEvolver', 'LSRTDEEvolver', 'CMAESEvolver',
    'RDEBase', 'RDExEvolver', 'RDE26Evolver',
    'Initializer', 'EVOLVERS', 'POPSIZE', 'popsize', 'replacement',
    'repair_start_from_zero',
]