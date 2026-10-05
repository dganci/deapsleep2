import pathlib
import re
import sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from campaign.needed_dims import needed  # noqa: E402
from utils.utils import HOST_RE  # noqa: E402
from .naming import reference_belongs_to  # noqa: E402

VERSION_RE = re.compile(
    rf'^(?P<host>{HOST_RE})_(?P<method>[a-z0-9&-]+)'
    r'(?:_F(?P<f>\d+))?(?:_D(?P<d>\d+))?$')

def _reference_table(reference: pathlib.Path, suite: str,
                     allow_other_suite: bool):
    '''The table to judge against, and the host it belongs to.'''
    host, ref_suite = reference_belongs_to(reference)
    if not reference.exists():
        here = (sorted(x.name for x in reference.parent.glob('*.csv'))
                if reference.parent.is_dir() else [])
        dims = ' '.join(str(d) for d in needed('bound'))
        raise SystemExit(
            f'{reference} does not exist.\n'
            f'  present: {", ".join(here) if here else "none"}\n'
            f'  to make this one:  python3 campaign/make_reference.py '
            f'--host {host} --dims {dims}\n'
            f'  (or, for a host with a published table, '
            f'campaign/import_reference.py)')
    if ref_suite != suite and not allow_other_suite:
        raise SystemExit(
            f'{reference.name} is {host} on {ref_suite}, and you are reading '
            f'{suite} results. F1 of one suite is not F1 of the other. Pass '
            f'--allow-other-suite to compare them anyway.')

    ref = pd.read_csv(reference, comment='#')
    doubled = ref[ref.duplicated(subset=['dim', 'func'], keep=False)]
    if not doubled.empty:
        pairs = sorted({(int(r['dim']), int(r['func'])) for _, r in doubled.iterrows()})
        raise SystemExit(
            f'{reference.name} has more than one row for {pairs[:5]}'
            f'{" and others" if len(pairs) > 5 else ""}. One cell, one reference '
            f'row - otherwise which one a verdict uses depends on the order.')
    return host, ref

def _baseline_row(csv: pathlib.Path, m):
    '''The baseline line of one table, or None when it holds no baseline.'''
    df = pd.read_csv(csv, index_col=0)
    base = [i for i in df.index if str(i).lower().startswith('base')]
    if not base:
        return None
    r = df.loc[base[0]]
    return dict(host=m['host'], func=int(m['f']), dim=int(m['d'] or 0),
                **{k: float(r[k]) for k in ('Best', 'Worst', 'Median')})

def _measured(results: pathlib.Path, suite: str, host: str):
    '''The baseline cell of every function found under the results tree.'''
    rows, seen = [], set()
    for filename, under_base in (('cec_table.csv', False),
                                 ('run_table.csv', True)):
        for csv in sorted(results.glob(f'{suite}/*/{filename}')):
            m = VERSION_RE.match(csv.parent.name)
            if not m or not m['f'] or m['host'] != host:
                continue
            if (m['method'] == 'base') != under_base:
                continue
            cell = (m['host'], m['f'], m['d'])
            if cell in seen:
                continue
            row = _baseline_row(csv, m)
            if row is None:
                continue
            seen.add(cell)
            rows.append(row)

    got = pd.DataFrame(rows)
    if got.empty:
        raise SystemExit(
            f'no {host} baseline cell under {results / suite}.\n'
            f'  The reference is fine; nothing is tabulated to compare it '
            f'to. Both phases have to have run:\n'
            f'    PHASE=reference   sbatch ... campaign/run.sbatch\n'
            f'    PHASE=comparisons sbatch ... campaign/run.sbatch\n'
            f'  or:  python3 campaign/run_local.py --phase reference --lines 1-6')
    return got