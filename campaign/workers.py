import multiprocessing

def context():
    '''The start method for workers: fork where there is one.'''
    return multiprocessing.get_context(
        'fork' if 'fork' in multiprocessing.get_all_start_methods()
        else multiprocessing.get_start_method())

def in_workers(func, tasks, jobs=1, per_worker=None):
    '''Every task in worker processes, none of which outlives per_worker tasks.'''
    tasks = list(tasks)
    jobs = max(1, int(jobs))
    size = max(1, jobs * int(per_worker)) if per_worker else max(1, len(tasks))
    ctx, out = context(), []
    for start in range(0, len(tasks), size):
        with ctx.Pool(processes=jobs) as pool:
            out += pool.map(func, tasks[start:start + size], chunksize=1)
    return out

def mapped(func, tasks, jobs=1, per_worker=None):
    '''Like in_workers, but one job runs here instead of in a worker.'''
    tasks = list(tasks)
    if int(jobs) <= 1:
        return [func(t) for t in tasks]
    return in_workers(func, tasks, jobs, per_worker)
