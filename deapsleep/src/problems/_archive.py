import shutil
import zipfile
from pathlib import Path

def have(paths) -> bool:
    '''Whether every one of those files is there and is not empty.'''
    return all(p.exists() and p.stat().st_size > 0 for p in paths)

def absent(files_for, funcs, dims) -> list[str]:
    '''Names of the files those functions need at those dimensions and lack.'''
    out = []
    for f in funcs:
        for d in dims:
            out += [p.name for p in files_for(f, d) if not p.exists()]
    return sorted(dict.fromkeys(out))

def install(src, want: set[str], dest: Path, verbose: bool = True) -> int:
    '''Copy the named files into dest, from a directory tree or a zip inside it.'''
    src = Path(src).expanduser().resolve()
    if not src.exists():
        if verbose:
            print(f'  {src} does not exist')
        return 0
    dest.mkdir(parents=True, exist_ok=True)
    want = set(want)
    if not want:
        return 0

    found: dict[str, Path] = {}
    archives: list[Path] = []
    for path in ([src] if src.is_file() else sorted(src.rglob('*'))):
        if path.suffix.lower() == '.zip':
            archives.append(path)
        elif path.is_file() and path.name in want and path.name not in found:
            found[path.name] = path

    for name, path in found.items():
        shutil.copy2(path, dest / name)

    still = want - set(found)
    for archive in archives:
        if not still:
            break
        try:
            with zipfile.ZipFile(archive) as zf:
                for info in zf.infolist():
                    name = Path(info.filename).name
                    if name in still:
                        with zf.open(info) as fh, open(dest / name, 'wb') as out:
                            shutil.copyfileobj(fh, out)
                        found[name] = archive
                        still.discard(name)
        except (zipfile.BadZipFile, OSError):
            continue

    if verbose:
        print(f'  installed {len(found)} files into {dest}')
        if still:
            print(f'  still missing {len(still)}, e.g. {sorted(still)[:3]}')
    return len(found)
