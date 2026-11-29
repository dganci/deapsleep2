import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.references import kind_labels  # noqa: E402
from campaign.validate_baselines import BAND_TOL  # noqa: E402

def outside_by_chance(m: int, n: int) -> float:
    '''P(the median of m runs falls outside the range of n others).'''
    j = (m + 1) // 2 if m % 2 else m // 2
    numerator = math.prod(m - i for i in range(j))
    denominator = math.prod(m + n - i for i in range(j))
    return 2.0 * numerator / denominator

def tally(table, runs: int, reference_runs_: int) -> dict:
    '''The numbers the paragraph below is written from, as a row of a table.'''
    from scipy.stats import binomtest

    total = len(table)
    outside = int((table['verdict'] == 'outside').sum())
    # missing cells
    missing = int((table['verdict'] == 'missing').sum())
    measured = total - missing
    per_function = outside_by_chance(runs, reference_runs_)
    decided = table[table['verdict'] != 'missing']
    # avoiding < 1e8 median vals (counted as 0)
    gap = (decided['reached'] - decided['ref_median']).abs()
    real = gap > BAND_TOL
    above = int(((decided['reached'] > decided['ref_median']) & real).sum())
    decided_n = int(real.sum())
    has_band = {'ref_best', 'ref_worst'} <= set(table.columns)
    below_best = (int((table['reached'] < table['ref_best'] - BAND_TOL).sum())
                  if has_band else 0)
    above_worst = (int((table['reached'] > table['ref_worst'] + BAND_TOL).sum())
                   if has_band else 0)
    return {
        'functions': total,
        'measured': measured,
        'inside': measured - outside,
        'outside': outside,
        'better_than_every_reference_run': below_best,
        'worse_than_every_reference_run': above_worst,
        'solved': int((table['verdict'] == 'solved').sum()),
        'missing': missing,
        'expected_outside': measured * per_function,
        'p_containment': (float(binomtest(outside, measured, per_function,
                                          alternative='greater').pvalue)
                          if measured else 1.0),
        'above_reference_median': above,
        'decided': decided_n,
        'p_direction': (float(binomtest(above, decided_n, 0.5).pvalue)
                        if decided_n else 1.0),
        'outside_on': ' '.join(f'F{int(f)}' for f in
                               table[table.verdict == 'outside']['func']),
    }

def reference_word(table) -> str:
    '''What to call the table being compared against, in one word.'''
    kind = str(table['ref_kind'].iloc[0]) if 'ref_kind' in table else 'unstated'
    return kind_labels(kind)[1]

def acceptance(table, runs: int, reference_runs_: int) -> str:
    '''Is this many outside surprising, and is there a direction to it?'''
    n = tally(table, runs, reference_runs_)
    word = reference_word(table)
    total, outside = n['measured'], n['outside']
    surprise, direction = n['p_containment'], n['p_direction']
    per_function = outside_by_chance(runs, reference_runs_)
    lines = [
        f'{n["inside"]} of {total} medians inside the {word} interval'
        + (f' ({n["missing"]} cells were never run, and are counted in neither).'
           if n['missing'] else '.'),
        f'Under "same algorithm" a median of {runs} runs falls outside a band drawn '
        f'from {reference_runs_}',
        f'with probability {per_function:.2g}, so {n["expected_outside"]:.2f} of '
        f'{total} is what chance alone gives.',
        f'  containment: {outside} outside, p = {surprise:.3g} '
        f'({"consistent" if surprise >= 0.05 else "NOT consistent"} at 5%)',
        f'  direction:   above the {word} median on '
        f'{n["above_reference_median"]} of {n["decided"]}, p = {direction:.3g} '
        f'({"no systematic offset" if direction >= 0.05 else "SYSTEMATIC offset"})',
    ]
    if outside:
        lines.append('  outside on ' + n['outside_on'].replace(' ', ', '))
        lines.append(
            f'    {n["better_than_every_reference_run"]} of them below the '
            f'{word} best (better here than every one of those runs), '
            f'{n["worse_than_every_reference_run"]} above the {word} worst '
            f'(worse here than every one of them)')
    lines.append('The band is wide but the median is stable, so a function outside it '
                 'is worth reading;')
    lines.append('the direction line is what catches a small offset that stays inside '
                 'the band.')
    return '\n'.join(lines)