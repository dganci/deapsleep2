import sys
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import re  # noqa: E402
import yaml  # noqa: E402
from deapsleep.src.core.evolver import Evolver  # noqa: E402
from deapsleep.src.core.popsize import popsize  # noqa: E402
from deapsleep.src.metrics.so_metrics import CEC_ZERO  # noqa: E402
from deapsleep.src.problems.cec2017._data import VALID_D  # noqa: E402
from deapsleep.src.utils.storer import (  # noqa: E402
    CEC2006_CHECKPOINTS, CEC2017_CHECKPOINTS, CEC2017C_CHECKPOINTS,
    CEC2024_CHECKPOINTS, CEC2026_CHECKPOINTS,
)

ROOT = Path(__file__).resolve().parents[1]
LAYERS = ROOT / 'deapsleep/experiments/configurations/problems/single'
MANIFEST = ROOT / 'campaign/manifest'

rows = []

def cells(phase, folder=None):
    '''The rows of a manifest phase.'''
    path = MANIFEST / f'{phase}.tsv'
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        c = line.split('\t')
        if folder and c[2] != folder and not re.fullmatch(folder, c[2]):
            continue
        dim = re.search(r'--n_var=(\d+)', c[9])
        out.append({'runs': int(c[6]), 'budget': int(c[7]),
                    'dim': int(dim.group(1)) if dim else None})
    return out

def one(values, otherwise='(no manifest)'):
    '''The single value a column takes.'''
    seen = sorted(set(values))
    if not seen:
        return otherwise
    return seen[0] if len(seen) == 1 else f'mixed: {seen}'


def check(source, item, want, got):
    rows.append((source, item, want, got, want == got))


def layer(name):
    with open(LAYERS / f'{name}.yaml') as fh:
        return yaml.safe_load(fh)

src = 'Awad et al. 2016, sec. 2.1-2.2'
bound = cells('bound', folder='cec2017')
check(src, 'MaxFES', '10000*D',
      one([f'{c["budget"] // c["dim"]}*D' if c['dim'] and
           c['budget'] % c['dim'] == 0 else f'{c["budget"]}@D={c["dim"]}'
           for c in bound]))
check(src, 'runs', 51, one([c['runs'] for c in bound]))
check(src, 'runs, in the problem layer', 51, layer('cec2017')['n_runs'])
check(src, 'dimensions', (10, 30, 50, 100),
      tuple(d for d in (10, 30, 50, 100) if d in VALID_D))
check(src, 'checkpoints', (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5,
                           0.6, 0.7, 0.8, 0.9, 1.0), CEC2017_CHECKPOINTS)
check(src, 'error floor', 1e-8, CEC_ZERO)
check(src, 'f* of function k', 700.0, 100.0 * 7)
check(src, 'terminate on error < 1e-8', 1e-8, Evolver.TARGET_TOL)

src = 'Wu et al. 2017, sec. 2'
c14 = layer('c14')
check(src, 'problems', 28, len(list(LAYERS.glob('c[0-9][0-9].yaml'))))
check(src, 'runs', 25, c14['n_runs'])
check(src, 'MaxFES at D=30', 20000 * 30, c14['base']['evolparams']['budget'])
check(src, 'dimension', 30, c14['n_var'])
check(src, 'checkpoints', (0.1, 0.5, 1.0), CEC2017C_CHECKPOINTS)
check(src, 'equality tolerance', 1e-4,
      __import__('deapsleep.src.problems.cec2017c', fromlist=['EPS_EQ']).EPS_EQ)
check(src, 'checkpoint grid selected', 'cec2017c',
      c14['base']['evolparams']['cec_checkpoints'])

src = 'Liang et al. 2006, sec. 2'
g5 = layer('g5')
check(src, 'problems', 24, len(list(LAYERS.glob('g[0-9].yaml')))
      + len(list(LAYERS.glob('g[0-9][0-9].yaml'))))
check(src, 'runs', 25, g5['n_runs'])
check(src, 'checkpoints', (0.01, 0.1, 1.0), CEC2006_CHECKPOINTS)

src = 'CEC2025/2026 technical reports'
check(src, 'bound-constrained sampling points', 1000, len(CEC2024_CHECKPOINTS))
check(src, 'constrained sampling points', 2000, len(CEC2026_CHECKPOINTS))
constrained = cells('constrained', folder=r'c\d\d')
check(src, 'constrained MaxFES', '20000*D',
      one([f'{c["budget"] // c["dim"]}*D' if c['dim'] and
           c['budget'] % c['dim'] == 0 else f'{c["budget"]}@D={c["dim"]}'
           for c in constrained]))

src = "each host's own paper"
D = 30
check(src, 'L-SHADE 18*D (Tanabe & Fukunaga 2014)', 18 * D, popsize('lshade', D))
check(src, 'NL-SHADE-RSP 30*D (Stanovov et al. 2021)', 30 * D, popsize('nlshade-rsp', D))
check(src, 'L-SRTDE 20*D (Stanovov & Semenkin 2024)', 20 * D, popsize('lsrtde', D))
check(src, 'RDEx 18*D (Tao et al. 2026, RDEx.cpp)', 18 * D, popsize('rdex', D))
check(src, 'RDE26 435 at D=30 (Tao et al. 2026)', 435, popsize('rde26', D))
check(src, 'CMA-ES 4+3ln(D) (Hansen)', 4 + int(3 * __import__('math').log(D)),
      popsize('cmaes', D))

def main() -> int:
    width = max(len(r[1]) for r in rows)
    current = None
    bad = 0
    for source, item, want, got, ok in rows:
        if source != current:
            print(f'\n{source}')
            current = source
        flag = 'ok ' if ok else 'BAD'
        print(f'  {flag}  {item:<{width}}  prescribed {want!s:<22} package {got!s}')
        bad += not ok
    print(f'\n{len(rows) - bad}/{len(rows)} conform')
    return 1 if bad else 0

if __name__ == '__main__':
    raise SystemExit(main())