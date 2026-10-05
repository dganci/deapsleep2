import numpy as np
import pandas as pd
from scipy.stats import chi2, f as fdist, rankdata, wilcoxon
from .designs import _label, cells, designs

def holm(pvalues):
    '''Holm-Bonferroni.'''
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted

def a12(a, b):
    '''Vargha-Delaney A12: the probability that a draw from a beats a draw from b.'''
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return np.nan
    diff = b[None, :] - a[:, None]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (a.size * b.size))

def friedman(tab: pd.DataFrame, value: str = 'Median',
             lower_is_better: bool = True) -> pd.DataFrame:
    '''Friedman rank of the methods within each host, one ranking per design.'''
    out = []
    if tab.empty or value not in tab:
        return pd.DataFrame()
    tab = tab.assign(cell=cells(tab))
    for (host, dim), group in tab.groupby(['host', 'dim'], dropna=False):
        for (design, base), members in designs(group).items():
            block = group[group['method'].isin([base, *members])]
            piv = block.pivot_table(index='cell', columns='method', values=value)
            piv = piv.dropna()
            if piv.empty or piv.shape[1] < 2:
                continue
            arr = piv.to_numpy() if lower_is_better else -piv.to_numpy()
            ranks = np.apply_along_axis(rankdata, 1, arr)
            n, k = ranks.shape
            row = pd.Series(ranks.mean(axis=0), index=piv.columns,
                            name=_label(host, dim, design))
            row['problems'] = n
            if k > 1 and n > 1:
                mean_ranks = ranks.mean(axis=0)
                stat = (12 * n / (k * (k + 1))
                        * float(np.sum((mean_ranks - (k + 1) / 2) ** 2)))
                row['friedman_chi2'] = stat
                row['p'] = float(chi2.sf(stat, k - 1))
                denom = n * (k - 1) - stat
                ff = float('inf') if denom <= 0 else (n - 1) * stat / denom
                row['iman_davenport_F'] = ff
                row['p_iman_davenport'] = (
                    0.0 if denom <= 0
                    else float(fdist.sf(ff, k - 1, (k - 1) * (n - 1))))
                q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
                       7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
                if k in q05:
                    row['critical_difference'] = q05[k] * np.sqrt(k * (k + 1) / (6 * n))
            out.append(row)
    return pd.DataFrame(out)

ALPHA = 0.05

def verdict(p, method, base, lower_is_better: bool = True, alpha: float = ALPHA):
    '''Win, tie or loss, from a corrected p-value and the two medians.'''
    p = np.asarray(pd.to_numeric(pd.Series(p), errors='coerce'), float)
    method = np.asarray(method, float)
    base = np.asarray(base, float)
    better = method < base if lower_is_better else method > base
    undecided = ~np.isfinite(p) | (p > alpha) | (method == base)
    return np.where(undecided, 'tie', np.where(better, 'win', 'loss'))

def winners(tab: pd.DataFrame, value: str = 'Median',
            lower_is_better: bool = True) -> pd.DataFrame:
    '''Win / tie / loss of every method against its own baseline.'''
    out = []
    if tab.empty or value not in tab:
        return pd.DataFrame()
    tab = tab.assign(cell=cells(tab))
    for (host, dim), group in tab.groupby(['host', 'dim'], dropna=False):
        for (design, base), members in designs(group).items():
            for met in members:
                piv = group[group['method'].isin([base, met])].pivot_table( # pairwise
                    index='cell', columns='method', values=value).dropna()
                if piv.empty or base not in piv or met not in piv:
                    continue
                a, b = piv[met].to_numpy(), piv[base].to_numpy()
                if a.size < 2 or np.allclose(a, b):
                    p = 1.0
                else:
                    # If zero difference is evidence, split between the two sums (Demsar 2006)
                    p = wilcoxon(a, b, zero_method='zsplit').pvalue
                out.append({'host': host, 'dim': dim, 'design': design,
                            'against': base, 'method': met,
                            'metric': value, 'problems': a.size,
                            'median_method': np.median(a),
                            'median_base': np.median(b), 'p': p,
                            'a12': a12(a, b) if lower_is_better else a12(b, a)})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    # Holm correction within one design and one metric
    df['p_holm'] = np.nan
    for _, idx in df.groupby(['design', 'metric']).groups.items():
        df.loc[idx, 'p_holm'] = holm(df.loc[idx, 'p'].to_numpy())
    df['verdict'] = verdict(df['p_holm'], df['median_method'], df['median_base'],
                            lower_is_better=lower_is_better)
    return df