import os
import subprocess
import tempfile
from pathlib import Path

def compile_suite(src: Path, shim: Path, lib: Path, label: str,
                  force: bool = False, cxx: str | None = None) -> Path:
    '''Compile one vendored suite to a shared library, atomically.'''
    build = lib.parent
    build.mkdir(parents=True, exist_ok=True)
    if lib.exists() and not force:
        if lib.stat().st_mtime >= max(src.stat().st_mtime, shim.stat().st_mtime):
            return lib

    fd, name = tempfile.mkstemp(dir=build, suffix='.so')
    os.close(fd)
    tmp = Path(name)
    cmd = [cxx or os.environ.get('CXX', 'g++'), '-O2', '-fPIC', '-shared',
           '-w', '-std=c++11', str(shim), str(src), '-o', str(tmp), '-lm']
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f'No C++ compiler: {cmd[0]!r} is not on PATH, so the official {label} '
            f'suite cannot be built. Install one, or name it in $CXX:\n'
            f'  cluster:  module load gcc      (or module avail gcc, to see it)\n'
            f'  conda:    conda install -c conda-forge gxx\n'
            f'  debian:   apt install g++') from None
    if res.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f'Failed to compile the {label} suite.\n'
                           f'command: {" ".join(cmd)}\n{res.stderr}')
    tmp.replace(lib)
    return lib
