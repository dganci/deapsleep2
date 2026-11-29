import pathlib
import sys
import numpy as np
from scipy.stats import mannwhitneyu

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deapsleep.main._compare_stats import a12  # noqa: E402

# A12 distance from a half at which an effect stops being, negligible, then small, then medium
# Vargha and Delaney (2000), Arcuri and Briand (2011)
MAGNITUDE = ((0.06, 'negligible'), (0.14, 'small'), (0.21, 'medium'))
ALPHA = 0.05
EQUIVALENCE_BAND = 0.14 # widest effect a baseline may show and to be still called in line

def magnitude(effect: float) -> str:
    '''The A12 magnitude: negligible, small, medium or large.'''
    distance = abs(float(effect) - 0.5)
    for edge, word in MAGNITUDE:
        if distance < edge:
            return word
    return 'large'

def agreement(ours, theirs, alpha: float = ALPHA) -> dict:
    '''One problem, two samples of one indicator - do they agree?'''
    ours = np.asarray(ours, float)
    theirs = np.asarray(theirs, float)
    ours = ours[np.isfinite(ours)]
    theirs = theirs[np.isfinite(theirs)]
    if ours.size < 2 or theirs.size < 2:
        return dict(runs=int(ours.size), ref_runs=int(theirs.size),
                    median=float(np.median(ours)) if ours.size else float('nan'),
                    ref_median=(float(np.median(theirs)) if theirs.size
                                else float('nan')),
                    p_difference=float('nan'), a12=float('nan'),
                    effect='unknown', agrees=False)

    # no normality assumed; pairing of a rank-sum test with A12
    # to compare randomised algorithms; Arcuri and Briand (2011) 
    statistic = mannwhitneyu(ours, theirs, alternative='two-sided')
    effect = float(a12(theirs, ours))
    # the normal approximation to the standard error of A12,
    # i.e. the Mann-Whitney statistic divided by nm
    n, m = ours.size, theirs.size
    error = float(np.sqrt((n + m + 1) / (12.0 * n * m)))
    half = 1.959963985 * error
    low, high = effect - half, effect + half
    return dict(
        runs=int(n), ref_runs=int(m),
        median=float(np.median(ours)), ref_median=float(np.median(theirs)),
        u=float(statistic.statistic), p_difference=float(statistic.pvalue),
        a12=effect, a12_low=float(low), a12_high=float(high),
        effect=magnitude(effect),
        agrees=bool(0.5 - EQUIVALENCE_BAND <= low
                    and high <= 0.5 + EQUIVALENCE_BAND))

def summarise(rows, alpha: float = ALPHA) -> str:
    '''One sentence over the per-problem agreements.'''
    total = len(rows)
    if not total:
        return 'nothing was compared.'
    agreeing = sum(1 for r in rows if r.get('agrees'))
    differing = [r for r in rows if r.get('p_difference') == r.get('p_difference')
                 and r['p_difference'] < alpha]
    def ours(row):
        return row.get('median', row.get('reached'))

    worse = [r for r in differing if ours(r) > r['ref_median']]
    better = [r for r in differing if ours(r) <= r['ref_median']]
    lines = [
        f'{agreeing} of {total} problems are in line with the reference: the '
        f'whole 95% interval of A12 lies inside 0.5 +- {EQUIVALENCE_BAND:g}, '
        f'which is an equivalence claim and not an absence of evidence.',
        f'{len(differing)} differ at {alpha:g} by the rank-sum test - '
        f'{len(worse)} worse here, {len(better)} better.',
    ]
    if differing:
        lines.append('  ' + ', '.join(
            f"{r.get('label', '?')} (A12 {r['a12']:.2f}, {r['effect']})"
            for r in differing))
    lines.append(
        'A12 is the probability that a run here beats a reference run, ties '
        'counting half; 0.5 is no difference and below it favours this package.')
    return '\n'.join(lines)

def standard_error(n: int, m: int | None = None) -> float:
    '''The normal-approximation standard error of A12 on two samples.'''
    m = n if m is None else m
    return float(np.sqrt((n + m + 1) / (12.0 * n * m)))

def runs_needed(band: float = EQUIVALENCE_BAND, alpha: float = ALPHA, power: float = 0.8) -> int:
    '''How many runs a side before two equal algorithms are called equal.'''
    from scipy.stats import norm
    z = float(norm.ppf(1.0 - alpha / 2.0))
    room = float(norm.ppf(0.5 + power / 2.0))
    n = 2
    while (z + room) * standard_error(n) > band:
        n += 1
    return n
