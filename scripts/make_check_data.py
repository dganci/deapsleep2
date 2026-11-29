import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'deapsleep' / 'src' / 'problems' / 'cec2017c'
OUT = ROOT / 'deapsleep' / 'tests' / 'check_data'

def build(workdir: Path) -> Path:
    '''Compile the official generator with D taken from the command line.'''
    src = (SUITE / 'generate_points.cpp').read_text()
    patched, n = re.subn(r'GNVars\s*=\s*30\s*;',
                         'GNVars = (argc > 1) ? atoi(argv[1]) : 30;', src)
    if n != 1:
        raise RuntimeError('generate_points.cpp no longer has the line to patch; '
                           'check it against upstream before trusting this.')
    (workdir / 'generate_points.cpp').write_text(
        '#include <cstdlib>\n' + patched)
    shutil.copy2(SUITE / 'cec17_test_COP.cpp', workdir / 'cec17_test_COP.cpp')
    exe = workdir / 'gen'
    res = subprocess.run(['g++', '-O2', '-w', '-std=c++11',
                          str(workdir / 'generate_points.cpp'), '-o', str(exe)],
                         capture_output=True, text=True, cwd=workdir,
                         check=False)
    if res.returncode != 0:
        raise RuntimeError(f'compilation failed:\n{res.stderr}')
    return exe

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dims', type=int, nargs='+', default=[10, 30, 50, 100],
                    choices=[10, 30, 50, 100])
    args = ap.parse_args()

    data = SUITE / 'inputData'
    if not data.is_dir() or not any(data.iterdir()):
        print(f'No official data in {data}.\n'
              'Install it first:\n'
              '  python -c "from deapsleep.src.problems.cec2017c import '
              "import_data; import_data('~/CEC2017')\"", file=sys.stderr)
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        exe = build(work)
        (work / 'inputData').symlink_to(data)
        for dim in args.dims:
            subprocess.run([str(exe), str(dim)], cwd=work, check=True,
                           stdout=subprocess.DEVNULL)
            files = sorted(work.glob(f'check_F*_D{dim}_.txt'))
            for f in files:
                shutil.move(str(f), OUT / f.name)
            print(f'  D={dim}: {len(files)} files')
    print(f'written to {OUT}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())