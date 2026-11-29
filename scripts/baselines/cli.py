import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.paths import figures_dir, tables_dir  # noqa: E402

FORMATS = ('pdf', 'png', 'svg')

def common_arguments(parser, runs: int, runs_help: str = '') -> None:
    '''The seven arguments both checks take.'''
    parser.add_argument('--runs', type=int, default=runs, help=runs_help or None)
    parser.add_argument('--budget', type=int, default=None,
                        help='evaluations per run; the protocol\'s by default')
    parser.add_argument('--seed', type=int, default=None,
                        help="override the campaign's own seed for each cell")
    parser.add_argument('--jobs', type=int, default=1,
                        help='runs at a time, one process each')
    parser.add_argument('--figure', action='store_true',
                        help='draw the panel as well as writing the table')
    parser.add_argument('--format', default='pdf', choices=list(FORMATS),
                        help='what --figure writes')
    parser.add_argument('--out', default=None,
                        help='where the table goes; the default is under '
                             'campaign/tables')

def draw(tables, fmt: str, **labels) -> list:
    '''Draw a check's panels from tables already on disk.'''
    import matplotlib

    matplotlib.use('Agg')
    from campaign.plots import baseline_vs_reference
    from deapsleep.src.utils.acmstyle import use_acm_style

    use_acm_style()
    made = []
    for table in tables:
        made += baseline_vs_reference(table, figures_dir(), fmt, **labels)
    for path in made:
        print(f'-> {path}')
    return made

def write(table, out, default_name: str):
    '''Write the table, making the directory if it is not there.'''
    dest = (pathlib.Path(out).expanduser() if out
            else tables_dir() / default_name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest, index=False)
    print(f'\n-> {dest}')
    return dest