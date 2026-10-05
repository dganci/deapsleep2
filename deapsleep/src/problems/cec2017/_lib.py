import ctypes
from pathlib import Path
from .._build import compile_suite
from .._native import lock  # noqa: F401

HERE = Path(__file__).resolve().parent
SRC = HERE / 'cec17_test_func.cpp'
SHIM = HERE / 'cec17_shim.cpp'
BUILD = HERE / '_build'
LIB = BUILD / 'libcec17.so'
_lib = None

def build(force: bool = False, cxx: str | None = None) -> Path:
    '''Compile the vendored official suite.'''
    return compile_suite(SRC, SHIM, LIB, 'CEC2017', force=force, cxx=cxx)

def load():
    '''Load the library once, with argtypes declared.'''
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(build()))
        dbl = ctypes.POINTER(ctypes.c_double)
        lib.cec17_eval.restype = None
        lib.cec17_eval.argtypes = [dbl, dbl, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.cec17_reset.restype = None
        lib.cec17_reset.argtypes = []
        lib.cec17_state.restype = None
        lib.cec17_state.argtypes = [ctypes.POINTER(ctypes.c_int)] * 2
        _lib = lib
    return _lib