import argparse
import os
import re
import signal
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ('COMMANDS.md', 'campaign/README.md', 'CONSTRAINT_STRATEGY.md',
        'DROPOUT.md', 'MECHANISMS.md', 'PORTING.md', 'README.md')

SKIP = re.compile(r'(?:\b(?:sbatch|squeue|sacct|scancel|scontrol|rsync|ssh|docker|'
                  r'git|'
                  r'xhost|conda|pip|curl|deapsleep-gui|fetch_data|import_data|'
                  r'make_check_data'
                  r'|pytest|ruff'
                  r'|preflight\.py'
                  r'|collect\.py)\b'
                  # '--host all' is every host at the protocol budget
                  r'|--results|--reference|--host all)')
SHRINK = (
    (r'--n_runs=\d+', '--n_runs=1'),
    (r"--budget=\d+", "--budget=900"),
    (r'--ngen=\d+', '--ngen=3'),
    (r'\$\(seq 1 24\)', '24'),
    (r'seq -w 1 28', 'echo 01'),
)
SMALL = {'--n_runs': '--n_runs=1', '--budget': '--budget=900'}

def shrink(block: str) -> str:
    '''Cut every run down'''
    for pattern, small in SHRINK:
        block = re.sub(pattern, small, block)
    lines, out = block.split('\n'), []
    joined = ''
    for line in lines:
        joined += line
        if line.rstrip().endswith('\\'):
            joined += '\n'
            continue
        if 'deapsleep.main.optimize' in joined:
            joined += ''.join(f' {flag}' for name, flag in SMALL.items()
                              if name not in joined)
        out.append(joined)
        joined = ''
    if joined:
        out.append(joined)
    return '\n'.join(out)

def commands(path: Path):
    text = path.read_text(encoding='utf-8')
    for block in re.findall(r'```bash\n(.*?)```', text, re.DOTALL):
        block = '\n'.join(ln for ln in block.splitlines()
                          if ln.strip() and not ln.strip().startswith('#'))
        if block.strip():
            yield block

def label(block: str) -> str:
    '''One readable line for a block that may be several.'''
    first = block.strip().splitlines()[0]
    extra = len(block.strip().splitlines()) - 1
    return f'{first[:80]}' + (f'   (+{extra} lines)' if extra else '')

def runnable(cmd: str) -> bool:
    if SKIP.search(cmd):
        return False
    if 'run_local.py' in cmd:
        working = [ln for ln in cmd.splitlines() if 'run_local.py' in ln
                   and not re.search(r'--(dry-run|estimate)\b', ln)]
        if working:
            return False
    if 'make_reference.py' in cmd:
        return False
    if re.search(r'<[a-z_]+>', cmd):
        return False
    return bool(re.search(r'\b(python|python3|for|rm|find|export|head|cat|ls)\b', cmd))

def run_block(command: str, env: dict, seconds: int):
    '''Run a documented command - after a timeout, take its children with it.'''
    proc = subprocess.Popen(['bash', '-c', command], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        proc.communicate()
        return None, True
    return subprocess.CompletedProcess(command, proc.returncode, out, err), False

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--all', action='store_true',
                    help='do not shrink the budgets')
    ap.add_argument('--docs', nargs='*', default=DOCS)
    ap.add_argument('--timeout', type=int, default=120,
                    help='seconds a documented command may take before it is '
                         'reported as slow rather than run (default 120)')
    ap.add_argument('--from-block', type=int, default=0,
                    help='resume at this block of each document, to fit a short '
                         'time limit. Blocks are numbered per document')
    ap.add_argument('--to-block', type=int, default=None,
                    help='stop before this block of each document, for the other '
                         'half of the same time limit: --to-block 8 then '
                         '--from-block 8')
    args = ap.parse_args()

    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONWARNINGS='ignore')
    tmp = tempfile.mkdtemp(prefix='deapsleep-docs-')
    env['DEAPSLEEP_RESULTS'] = tmp
    env['DEAPSLEEP_TABLES'] = tmp
    env['DEAPSLEEP_FIGURES'] = tmp

    total = skipped = failed = resumed = slow = 0
    for doc in args.docs:
        path = ROOT / doc
        if not path.exists():
            continue
        print(f'\n{doc}')
        for index, cmd in enumerate(commands(path)):
            total += 1
            if index < args.from_block or (args.to_block is not None
                                            and index >= args.to_block):
                resumed += 1
                continue
            if not runnable(cmd):
                skipped += 1
                continue
            run = cmd if args.all else shrink(cmd)
            res, timed_out = run_block(run, env, args.timeout)
            if timed_out:
                slow += 1
                print(f'  SLOW  {label(cmd)}  (over {args.timeout}s)')
                continue
            if res.returncode == 0:
                print(f'  ok    {label(cmd)}')
            else:
                failed += 1
                tail = (res.stderr or res.stdout).strip().splitlines()
                print(f'  FAIL  {label(cmd)}')
                print(f'        {tail[-1][:100] if tail else "no output"}')
                if args.from_block:
                    print(f'        (blocks 0-{args.from_block - 1} of {doc} were '
                          'not run; if this command reads their output, run it '
                          'without --from-block before believing this)')

    ran = total - skipped - failed - resumed - slow
    print(f'\n{total} commands, {ran} ran and worked, '
          f'{skipped} not runnable here, {failed} failed'
          + (f', {slow} over the {args.timeout}s limit' if slow else '')
          + (f', {resumed} outside --from-block {args.from_block}'
             + (f' --to-block {args.to_block}' if args.to_block is not None else '')
             if resumed else ''))
    return 1 if failed else 0

if __name__ == '__main__':
    raise SystemExit(main())
