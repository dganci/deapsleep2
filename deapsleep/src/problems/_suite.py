import ctypes
import os
import numpy as np
from ._native import lock

class NativeProblem:
    '''Common machinery for the two vendored C suites.'''

    #: the entry points the suite exposes, and where its data sits
    STATE = RESET = ''
    HERE = None

    def _library(self):
        '''The suite's loaded shared library.'''
        raise NotImplementedError

    def _prime(self):
        '''Evaluate once, so the library reads its data files.'''
        raise NotImplementedError

    def _load(self) -> None:
        '''Make the library's single global state ours.'''
        nx, fn = ctypes.c_int(0), ctypes.c_int(0)
        getattr(self._lib, self.STATE)(ctypes.byref(nx), ctypes.byref(fn))
        if (nx.value, fn.value) == (self.n_var, self.func_num):
            return
        cwd = os.getcwd()
        try:
            os.chdir(self.HERE)
            getattr(self._lib, self.RESET)()
            self._prime()
        finally:
            os.chdir(cwd)

    def _ensure_loaded(self) -> None:
        '''Load it, taking the lock. For callers that are not already holding it.'''
        with lock:
            self._load()

    def _points(self, X) -> np.ndarray:
        '''The caller's points, checked against the width this problem expects.'''
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X.shape[1] != self.n_var:
            raise ValueError(f'Expected {self.n_var} variables, got {X.shape[1]}.')
        return X

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != '_lib'}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lib = self._library()
        self._ensure_loaded()
