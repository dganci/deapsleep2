import ctypes
from pathlib import Path
from .._build import compile_suite
from .._native import lock  # noqa: F401

HERE = Path(__file__).resolve().parent
SRC = HERE / 'cec17_test_COP.cpp'
SHIM = HERE / 'cop_shim.cpp'
BUILD = HERE / '_build'
LIB = BUILD / 'libcec17c.so'

_lib = None

def build(force: bool = False, cxx: str | None = None) -> Path:
    '''Compile the vendored official suite.'''
    return compile_suite(SRC, SHIM, LIB, 'CEC2017-C', force=force, cxx=cxx)

def load():
    '''Load the library once, with argtypes declared.'''
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(build()))
        dbl = ctypes.POINTER(ctypes.c_double)
        cint = ctypes.POINTER(ctypes.c_int)
        lib.cop_eval.restype = None
        lib.cop_eval.argtypes = [dbl, dbl, dbl, dbl,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.cop_reset.restype = None
        lib.cop_reset.argtypes = []
        lib.cop_state.restype = None
        lib.cop_state.argtypes = [cint, cint]
        lib.cop_meta.restype = None
        lib.cop_meta.argtypes = [ctypes.c_int] + [cint] * 5
        _lib = lib
    return _lib