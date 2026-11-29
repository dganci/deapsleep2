import pathlib
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parents[1]
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent / 'scripts') not in sys.path:
    sys.path.insert(0, str(HERE.parent / 'scripts'))

from baselines.references import kind_labels  # noqa: E402
from collect import ALPHA, verdict  # noqa: E402
from deapsleep.src.utils.acmstyle import ensure as acm  # noqa: E402
from deapsleep.src.utils.acmstyle import escape, save  # noqa: E402
from utils.utils import METHOD_LABELS  # noqa: E402

__all__ = ['ALPHA', 'COLOURS', 'FRIEDMAN_STATS', 'LABELS',
           'MORE_IS_BETTER', 'acm', 'colour', 'escape', 'key', 'kind_labels',
           'save_figure', 'verdict', 'verdict_column']

COLOURS = {'base': '#4C72B0', 'pdrop': "#CD4D4D", 'idrop': '#55A868',
           'ipdrop1': '#8172B2', 'ipdrop2': '#CCB974', 'ipdrop3': '#64B5CD',
           'pdrop-e': '#E17C05', 'ipdrop1-e': '#3B2C70', 'ipdrop3-e': '#1D6F8C'}

LABELS = {label: key for key, label in METHOD_LABELS.items()}
MORE_IS_BETTER = {'Hypervolume', 'feasible'}

FRIEDMAN_STATS = ('problems', 'friedman_chi2', 'p', 'iman_davenport_F',
                  'p_iman_davenport', 'critical_difference')

def key(method) -> str:
    '''The short name of a method, whichever of the two vocabularies it arrives in.'''
    name = str(method)
    return LABELS.get(name, name)

def colour(method: str) -> str:
    '''A method's colour, or its family's when it is one of the family at other rates.'''
    name = key(method)
    return COLOURS.get(name) or COLOURS.get(name.split('-')[0], '#999999')

def verdict_column(df: pd.DataFrame, alpha: float = ALPHA) -> np.ndarray:
    '''The verdict collect.py already decided, or the same rule applied here.'''
    if 'verdict' in df:
        return df['verdict'].to_numpy()
    metric = df['metric'].iloc[0] if 'metric' in df and len(df) else 'Median'
    return verdict(df['p_holm'], df['median_method'], df['median_base'],
                   lower_is_better=metric not in MORE_IS_BETTER, alpha=alpha)

def save_figure(fig, out: pathlib.Path, name: str, fmt: str) -> pathlib.Path:
    '''One panel to disk, at the resolution a submission wants.'''
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f'{name}.{fmt}'
    save(fig, dest, dpi=300)
    plt.close(fig)
    return dest