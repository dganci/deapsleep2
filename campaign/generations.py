#!/usr/bin/env python3
# How many generations each baseline ran on its evaluation budget, so that a
# second campaign can give every method that many generations instead.

import argparse
import csv
import pathlib
import pickle
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from analysis.reading import VERSION_RE  # noqa: E402

COLUMNS = ('host', 'folder', 'dim', 'ngen')

def generations(cell: pathlib.Path) -> int:
    '''The most generations any run of the cell made, counted as --ngen counts them.'''
    held = cell / 'budget_gen_map.csv'
    if held.exists():
        with held.open(newline='', encoding='utf-8') as handle:
            last = list(csv.DictReader(handle))[-1]
        return 1 + max(int(float(v)) for k, v in last.items() if k.startswith('run'))
    with open(cell / 'log_list.pkl', 'rb') as f:
        return max(len(lg) for lg in pickle.load(f))

def table(root: pathlib.Path) -> dict:
    '''The longest baseline run per host, problem folder and size.'''
    out = {}
    for cell in sorted(p.parent for p in root.glob('*/*_base*/log_list.pkl')):
        m = VERSION_RE.match(cell.name)
        if not (m and m['met'] == 'base' and not m['rate']):
            continue
        key = (m['host'], cell.parent.name, m['d'] or '')
        out[key] = max(out.get(key, 0), generations(cell))
    return out

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='~/deapsleep2-results')
    ap.add_argument('--out', default=str(HERE / 'tables' / 'generations.csv'))
    args = ap.parse_args()

    counts = table(pathlib.Path(args.results).expanduser())
    out = pathlib.Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for (host, folder, dim), n in sorted(counts.items()):
            writer.writerow((host, folder, dim, n))
    print(f'{len(counts)} baselines -> {out}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
