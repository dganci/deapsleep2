import pandas as pd

def cells(tab: pd.DataFrame) -> pd.Series:
    '''What a method is ranked over: one problem instance, as one label.'''
    func = tab['func'].map(lambda v: '' if pd.isna(v) else f'_F{int(v)}')
    return tab['problem'].astype(str) + func

ABLATION_BASE = 'abl-000'

ESTIMATOR = ('idrop-sub-ipw', 'idrop-sub-raw', 'idrop-exp-raw')

def design_of(method: str, rate=None) -> tuple[str, str]:
    '''The design a method belongs to, and the baseline that design is read against.'''
    name = str(method)
    if name.startswith('abl-'):
        return 'ablation', ABLATION_BASE
    if rate is not None and not pd.isna(rate):
        return 'rates', 'base'
    if name in ESTIMATOR:
        return 'estimator', 'base'
    return 'main', 'base'

def designs(g: pd.DataFrame) -> dict:
    '''The designs one host-and-dimension group holds, each with the methods in it.'''
    rates = (g['rate'] if 'rate' in g
             else pd.Series([None] * len(g), index=g.index, dtype=object))
    out: dict = {}
    for method, rate in dict(zip(g['method'], rates)).items():
        key = design_of(method, rate)
        if method == key[1]:
            continue
        out.setdefault(key, set()).add(method)
    return {k: sorted(v) for k, v in sorted(out.items())}

def _label(host, dim, design: str) -> str:
    '''The name of one ranking: host, dimension, and the design when it is not the main one.'''
    name = f'{host}_D{dim:.0f}' if pd.notna(dim) else str(host)
    return name if design == 'main' else f'{name}_{design}'