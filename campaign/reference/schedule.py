import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.utils import protocol_budget  # noqa: E402

RECYCLE_AFTER = 3_000_000 # evaluations, ~ 150 MB of memory leakage

# leakage = n. evaluations * D
RECYCLE_AFTER_SCALED = RECYCLE_AFTER * 30 # scaled for D = 30

def tasks_per_worker(budget: int, dim: int) -> int:
    '''How many runs a worker takes before it is replaced.'''
    budget = max(int(budget), 1)
    return max(1, min(RECYCLE_AFTER // budget,
                      RECYCLE_AFTER_SCALED // (budget * max(int(dim), 1))))

def _available_mib() -> float | None:
    '''What the machine will actually give or None where that cannot be read.'''
    try:
        with open('/proc/meminfo') as fh:
            for line in fh:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None

def _resident_mib() -> float:
    try:
        with open('/proc/self/status') as fh:
            for line in fh:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024
    except OSError:
        return 0.0
    return 0.0

def announce(host, dims, funcs, runs, jobs) -> None:
    cells = len(dims) * len(funcs)
    evaluations = sum(protocol_budget(d) for d in dims) * len(funcs) * runs
    print(f'{host}: {cells} cells ({len(dims)} dimensions x {len(funcs)} '
          f'functions), {runs} runs each')
    spaced = f'{evaluations:,}'.replace(',', ' ')
    print(f'  {spaced} evaluations in total, {jobs} at a time')
    for dim in dims:
        print(f'  D={dim:<4} {protocol_budget(dim):>8} evaluations a run, a worker '
              f'takes {tasks_per_worker(protocol_budget(dim), dim)} run(s) before '
              f'it is replaced')

    # a worker is a fork of this process and holds one run of its own
    per_worker = max(_resident_mib(), 64.0)
    want = per_worker * jobs
    available = _available_mib()
    if available is None:
        return
    print(f'  about {want:.0f} MiB across the workers, '
          f'{available:.0f} MiB available')
    if want > 0.8 * available:
        raise SystemExit(
            f'\n{jobs} workers would want about {want:.0f} MiB and this '
            f'machine has {available:.0f} MiB free. Nothing has been run.\n'
            f'  --jobs {max(1, int(0.8 * available / per_worker))}, or free '
            f'memory, or fewer --dims at a time.')