from pathlib import Path
from .._archive import absent, have, install
from ._lib import HERE

DATA = HERE / 'input_data'
URL = ('https://raw.githubusercontent.com/VladimirStanovov/'
       'L-SRTDE_CEC-2024/main/input_data/')

DEFAULT_SRC = Path.home() / 'CEC2017-BoundContrained'
VALID_D = (2, 10, 20, 30, 50, 100)
EXCLUDED = (2,) # F2

def functions(include_excluded: bool = False) -> list[int]:
    '''The 29 ranked function numbers (30 with F2).'''
    return [f for f in range(1, 31) if include_excluded or f not in EXCLUDED]

def optimum(func_num: int) -> float:
    '''f* of function k. The suite adds this bias internally: f* = 100 k.'''
    return 100.0 * func_num

def files_for(func_num: int, dim: int) -> list[Path]:
    '''The data files function (func_num, dim) needs.'''
    need = [DATA / f'M_{func_num}_D{dim}.txt', DATA / f'shift_data_{func_num}.txt']
    if 11 <= func_num <= 20 or func_num in (29, 30):
        need.append(DATA / f'shuffle_data_{func_num}_D{dim}.txt')
    return need

def data_available(func_num: int, dim: int) -> bool:
    return have(files_for(func_num, dim))

def fetch_data(dims=(10, 30), funcs=None, verbose: bool = True) -> None:
    '''Download any missing input_data files for the requested dimensions.'''
    from urllib.request import urlopen

    DATA.mkdir(parents=True, exist_ok=True)
    names = []
    for f in funcs or functions(include_excluded=True):
        for d in dims:
            names += [p.name for p in files_for(f, d)]

    for name in dict.fromkeys(names):
        dest = DATA / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        try:
            with urlopen(URL + name, timeout=60) as r:
                dest.write_bytes(r.read())
            if verbose:
                print(f'  fetched {name}')
        except Exception as exc:                     
            if verbose:
                print(f'  SKIPPED {name}: {exc}')

def missing(dims=(10, 30), funcs=None) -> list[str]:
    '''Names of the files the requested dimensions need and do not have.'''
    return absent(files_for, funcs or functions(include_excluded=True), dims)

def import_data(src=None, dims=(10, 30), verbose: bool = True) -> int:
    '''Install the official input_data files from a local copy of the archive.'''
    return install(src or DEFAULT_SRC, set(missing(dims)), DATA, verbose)