from pathlib import Path
from .._archive import absent, have, install
from ._lib import HERE

DATA = HERE / 'inputData'
DEFAULT_SRC = Path.home() / 'CEC2017'
VALID_D = (10, 30, 50, 100)
N_PROBLEMS = 28

def problems() -> list[int]:
    '''The problem numbers, 1..28.'''
    return list(range(1, N_PROBLEMS + 1))

def files_for(func_num: int, dim: int) -> list[Path]:
    '''The data files problem (func_num, dim) needs.'''
    need = [DATA / f'shift_data_{func_num}.txt']
    if func_num == 5:
        need += [DATA / f'M1_5_D{dim}.txt', DATA / f'M2_5_D{dim}.txt']
    elif func_num == 2 or func_num > 20:
        need.append(DATA / f'M_{func_num}_D{dim}.txt')
    return need

def data_available(func_num: int, dim: int) -> bool:
    return have(files_for(func_num, dim))

def missing(dims=VALID_D) -> list[str]:
    '''Names of the files the requested dimensions need and do not have.'''
    return absent(files_for, problems(), dims)

def import_data(src=None, dims=VALID_D, verbose: bool = True) -> int:
    '''Install the official inputData files from a local copy of the archive.'''
    return install(src or DEFAULT_SRC, set(missing(dims)), DATA, verbose)