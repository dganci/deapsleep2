import pathlib
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parents[1]
FIELDS = 10

def _manifest_rows(manifest_dir: pathlib.Path):
    '''The manifests split by what each row has to leave behind.'''
    runs, comparisons = set(), set()
    for tsv in sorted(manifest_dir.glob('*.tsv')):
        for line in tsv.read_text().splitlines():
            if not line.strip():
                continue
            cols = line.split('\t')
            if len(cols) != FIELDS:
                raise ValueError(f'{tsv.name}: {len(cols)} columns, expected '
                                 f'{FIELDS}: {line[:60]!r}')
            key = (cols[2], cols[3])
            if cols[0] == 'comparisons':
                comparisons.add((key, cols[1].startswith('multi.')))
            else:
                runs.add((key, False))
    return sorted(runs), sorted(comparisons)

def skipped(manifest_dir=None) -> list:
    '''The cells the manifest left out by design, as its skipped.txt names them.'''
    path = (manifest_dir or (HERE / 'manifest')) / 'skipped.txt'
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text().splitlines()
             if ln.strip() and not ln.startswith('#')]
    return [tuple(ln.split('\t')) for ln in lines[1:]]

def audit(root: pathlib.Path, tab: pd.DataFrame, manifest_dir=None,
          mo: pd.DataFrame | None = None):
    '''Split the campaign into what is absent, what is present but unusable.'''
    manifest_dir = manifest_dir or (HERE / 'manifest')
    runs, comparisons = _manifest_rows(manifest_dir)
    expected = {key for key, _ in runs} | {key for key, _ in comparisons}
    on_disk = {(d.parent.name, d.name) for d in root.glob('*/*') if d.is_dir()}
    usable = {(problem, version) for problem, version in on_disk
              if (root / problem / version / 'hof.pkl').exists()}

    tabled = set() if tab is None or tab.empty else set(
        zip(tab['problem'], tab['version']))
    tabled |= set() if mo is None or mo.empty else set(
        zip(mo['problem'], mo['version']))
    uncompared = sorted(
        key for key, is_multi in comparisons
        if key not in tabled
        or not (root / key[0] / key[1]
                / ('mo_table.csv' if is_multi else 'cec_table.csv')).exists())

    return (sorted({key for key, _ in runs} - on_disk),
            sorted(({key for key, _ in runs} & on_disk) - usable),
            uncompared,
            expected)