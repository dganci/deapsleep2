import pathlib
import re
import sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
#: where the tables a host is checked against live
REFERENCES = ROOT / 'campaign' / 'references'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def seed_for(folder, version):
    '''The seed the campaign gives one cell, from the manifests themselves.'''
    for tsv in sorted((ROOT / 'campaign/manifest').glob('*.tsv')):
        for line in tsv.read_text().splitlines():
            cols = line.split('\t')
            if len(cols) == 10 and cols[2] == folder and cols[3] == version:
                return int(cols[8])
    return None

def budget_for(folder, version):
    '''The budget the campaign gives one cell, from the manifests themselves.'''
    for tsv in sorted((ROOT / 'campaign/manifest').glob('*.tsv')):
        for line in tsv.read_text().splitlines():
            cols = line.split(chr(9))
            if len(cols) == 10 and cols[2] == folder and cols[3] == version:
                return int(cols[7])
    return None

def campaign_seed(host, dim, func_num):
    '''The seed the campaign gives this cell, so k runs here are its first k runs.'''
    return seed_for('cec2017', f'{host}_base_F{func_num}_D{dim}')

def reference_runs(reference: pathlib.Path, fallback: int = 51) -> int:
    '''How many runs the reference table summarises, read out of its own header.'''
    head = ''.join(line for line in reference.read_text(encoding='utf-8').splitlines(True)
                   if line.startswith('#'))
    found = re.search(r'over (\d+) (?:independent )?runs', head)
    return int(found.group(1)) if found else fallback

KINDS = {
    'published': ('published', 'published'),
    'reproduction': ('independent reproduction', 'reproduction'),
    'reference': ("reference run of the author's code", 'reference'),
    'unstated': ('reference, provenance unstated', 'reference'),
}

def reference_kind(reference: pathlib.Path) -> str:
    '''Published, reproduced by a third party, or run here from the author's code.'''
    try:
        head = ''.join(line for line
                       in reference.read_text(encoding='utf-8').splitlines(True)
                       if line.startswith('#'))
    except OSError:
        return 'unstated'
    if 'NOT A PUBLISHED TABLE' in head:
        return 'reference'
    if 'third-party reproduction' in head:
        return 'reproduction'
    if 'as published' in head:
        return 'published'
    return 'unstated'

def kind_labels(kind: str) -> tuple:
    '''The long and short names for a kind, falling back to naming it plainly.'''
    return KINDS.get(kind, (str(kind), str(kind)))

def no_reference(host: str, dim: int, reference: pathlib.Path) -> str:
    '''What to do when there is no table to check against - which for the GA is never.'''
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        'make_reference', ROOT / 'campaign/make_reference.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if host in module.NO_REFERENCE:
        return (f'There is no reference for {host}, and there cannot be one.\n\n'
                + module.NO_REFERENCE[host])
    here = sorted(p.name for p in REFERENCES.glob('*.csv'))
    return (f'{reference} does not exist.\n  present: {", ".join(here) or "none"}\n'
            f'  make one: python3 campaign/make_reference.py --host {host} '
            f'--dims {dim}\n'
            f'  (it runs the authors\' own implementation; see COMMANDS.md for '
            f'what each one costs)')

def reference_for(host: str, dim: int, suite: str = 'cec2017',
                  where: pathlib.Path = REFERENCES) -> pathlib.Path:
    '''The table for this host with rows at this dimension, the plain name first.'''
    plain = where / f'{host}_{suite}.csv'
    for path in sorted(where.glob(f'{host}_{suite}*.csv'),
                       key=lambda q: (q != plain, q.name)):
        try:
            table = pd.read_csv(path, comment='#')
        except Exception:
            continue
        if 'dim' in table and (table['dim'] == dim).any():
            return path
    return plain
