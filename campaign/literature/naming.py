import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.utils import HOST_RE  # noqa: E402

REFERENCE_NAME = re.compile(
    rf'^(?P<host>{HOST_RE})_(?P<suite>cec\d{{4}}c?)'
    r'(?:_(?P<label>[a-z0-9-]+))?$')

def reference_belongs_to(reference: pathlib.Path) -> tuple[str, str]:
    '''The host and suite a reference table is for, from its file name.'''
    m = REFERENCE_NAME.match(reference.stem)
    if not m:
        raise SystemExit(
            f'cannot tell which algorithm and suite {reference.name} is for. '
            f'Name it <host>_<suite>[_<label>].csv, e.g. '
            f'lsrtde_cec2017_authorcode.csv.')
    return m['host'], m['suite']
