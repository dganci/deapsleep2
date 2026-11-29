import pathlib
import sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
for where in (ROOT, ROOT / 'scripts'):
    if str(where) not in sys.path:
        sys.path.insert(0, str(where))

from baselines.references import reference_kind, reference_runs  # noqa: E402

BAND_TOL = 1e-8  # Awad et al. 2016

def verdict_of(median: float, row) -> str:
    '''Where one baseline median falls against one published row.'''
    best, worst = float(row['best']), float(row['worst'])
    if worst <= BAND_TOL:
        return 'solved' if median <= BAND_TOL else 'outside'
    if best - BAND_TOL <= median <= worst + BAND_TOL:
        return 'solved' if median <= BAND_TOL else 'in range'
    return 'outside'

def _verdicts(ref, got, reference: pathlib.Path, suite: str, host: str):
    '''One verdict per row of the reference.'''
    kind = reference_kind(reference)
    n_ref = reference_runs(reference)
    verdicts = []
    for _, r in ref.iterrows():
        cell = got[(got.func == r['func']) & (got.dim == r['dim'])]
        if cell.empty:
            verdicts.append(dict(dim=r['dim'], func=r['func'], verdict='missing'))
            continue
        med = float(cell['Median'].iloc[0])
        verdicts.append(dict(dim=r['dim'], func=r['func'], verdict=verdict_of(med, r),
                          reached=med, ref_best=r['best'], ref_worst=r['worst'],
                          ref_median=r['median'],
                          ref_runs=n_ref, ref_kind=kind))
    out = pd.DataFrame(verdicts)
    out.insert(0, 'host', reference.stem)
    out.insert(1, 'suite', suite)
    print(f'{host} on {suite}, against {reference.name}')
    print(out.groupby(['dim', 'verdict']).size().unstack(fill_value=0))
    outside = out[out.verdict == 'outside']
    if not outside.empty:
        print('\nfunctions outside the reference interval:')
        print(outside.to_string(index=False, float_format=lambda v: f'{v:.3e}'))
    return out
