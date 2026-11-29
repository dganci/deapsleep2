import pathlib
import re
import sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.utils import HOST_RE, METHOD_LABELS  # noqa: E402

METHODS = list(METHOD_LABELS)

VERSION_RE = re.compile(
    rf'^(?P<host>{HOST_RE})_(?P<met>.+?)'
    r'(?:_r(?P<rate>\w+?))?(?:_F(?P<f>\d+))?(?:_D(?P<d>\d+))?$')

LABEL = {v: k for k, v in METHOD_LABELS.items()}

def _read(root: pathlib.Path, name: str) -> pd.DataFrame:
    '''Every <name>.csv under root, tagged with the cell it came from.'''
    rows = []
    for csv in sorted(root.glob(f'*/*/{name}')):
        m = VERSION_RE.match(csv.parent.name)
        if not m:
            continue
        df = pd.read_csv(csv, index_col=0)
        for label, r in df.iterrows():
            method = LABEL.get(str(label), str(label))
            if m['met'].startswith(f'{method}-'):
                method = m['met']
            rows.append({
                'problem': csv.parent.parent.name,
                'version': csv.parent.name,
                'func': int(m['f']) if m['f'] else None,
                'dim': int(m['d']) if m['d'] else None,
                'rate': m['rate'],
                'host': m['host'],
                'method': (f'{method}_r{m["rate"]}'
                           if m['rate'] and method != 'base' else method),
                'line': label,
                **r.to_dict()})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates(
        subset=['problem', 'func', 'dim', 'host', 'method'])

def read_tables(root: pathlib.Path) -> pd.DataFrame:
    '''Every cec_table.csv: the single-objective cells.'''
    return _read(root, 'cec_table.csv')

def read_mo_tables(root: pathlib.Path) -> pd.DataFrame:
    '''Every mo_table.csv: the multi-objective cells.'''
    return _read(root, 'mo_table.csv')