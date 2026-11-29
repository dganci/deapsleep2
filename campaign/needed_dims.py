import re
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent / 'manifest'

SUITES = {
    'bound': ('bound', 'reference', 'ablation', 'rates'),
    'constrained': ('constrained',),
}

def _dims_in(phase: str) -> set[int]:
    path = MANIFEST / f'{phase}.tsv'
    if not path.exists():
        return set()
    dims = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cols = line.split('\t')
        folder, extra = cols[2], cols[-1]
        if not (folder == 'cec2017' or re.fullmatch(r'c\d\d', folder)):
            continue
        m = re.search(r'--n_var=(\d+)', extra)
        dims.add(int(m.group(1)) if m else 30)
    return dims

def needed(suite: str) -> tuple[int, ...]:
    '''Sorted dimensions the given suite is run at, across every phase.'''
    if suite not in SUITES:
        raise ValueError(f'unknown suite {suite!r}; expected one of {sorted(SUITES)}')
    dims: set[int] = set()
    for phase in SUITES[suite]:
        dims |= _dims_in(phase)
    return tuple(sorted(dims))

if __name__ == '__main__':
    for suite in SUITES:
        print(f'{suite:14s} {needed(suite)}')