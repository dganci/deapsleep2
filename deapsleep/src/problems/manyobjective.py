from pymoo.problems import get_problem

# The number of distance variables each DTLZ is defined with,
# Deb et al. (2002): n_var = M + k - 1.
K = {'dtlz1': 5, 'dtlz2': 10, 'dtlz3': 10, 'dtlz4': 10, 'dtlz7': 20}

def n_var_for(kind: str, n_obj: int) -> int:
    '''The number of variables that DTLZ is defined with at this many objectives.'''
    if kind not in K:
        raise ValueError(f'{kind!r} is not one of {sorted(K)}')
    return int(n_obj) + K[kind] - 1

def dtlz(n_var: int, kind: str, n_obj: int):
    '''One DTLZ problem, at the objective count its layer asks for.'''
    want = n_var_for(kind, n_obj)
    if int(n_var) != want:
        raise ValueError(
            f'{kind} on {n_obj} objectives is defined with '
            f'n_var = M + k - 1 = {want}, and the layer says {n_var}. The two '
            f'have to agree or the problem is not the one being named.')
    return get_problem(kind, n_var=want, n_obj=int(n_obj))