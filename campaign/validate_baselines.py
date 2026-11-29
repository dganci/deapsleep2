#!/usr/bin/env python3
import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from literature.measuring import (  # noqa: E402,F401
    VERSION_RE, _baseline_row, _measured, _reference_table,
)
from literature.naming import REFERENCE_NAME, reference_belongs_to  # noqa: E402,F401
from literature.paper import PAPER_PARAMS, check_config, show_params  # noqa: E402,F401
from literature.verdicts import BAND_TOL, _verdicts, verdict_of  # noqa: E402,F401

def compare_with_reference(results: pathlib.Path, reference: pathlib.Path,
                           suite: str, allow_other_suite: bool = False):
    '''Compare the baseline runs with a reference table, function by function.'''
    host, ref = _reference_table(reference, suite, allow_other_suite)
    got = _measured(results, suite, host)
    return _verdicts(ref, got, reference, suite, host)

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--params', action='store_true')
    ap.add_argument('--results', default='~/deapsleep2-results')
    ap.add_argument('--reference', default=None)
    ap.add_argument('--suite', default='cec2017')
    ap.add_argument('--allow-other-suite', action='store_true',
                    help='compare a reference table from a different suite; the '
                         'functions do not correspond, so the verdicts do not '
                         'either')
    ap.add_argument('--out', default=None,
                    help='default: campaign/tables/reference_check_<reference-stem>.csv')
    args = ap.parse_args()

    if args.params or not args.reference:
        show_params()
        if not args.reference:
            return
    out = compare_with_reference(pathlib.Path(args.results).expanduser(),
                    pathlib.Path(args.reference), args.suite,
                    allow_other_suite=args.allow_other_suite)
    stem = pathlib.Path(args.reference).stem
    dest = (pathlib.Path(args.out).expanduser() if args.out else
            HERE / 'tables' / f'reference_check_{stem}.csv')
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f'\n-> {dest}')

if __name__ == '__main__':
    main()