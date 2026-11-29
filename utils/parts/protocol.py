PROTOCOL_FE_PER_DIM = 10_000 # shared across ll scripts

def protocol_budget(dim: int) -> int:
    '''MaxFES for the bound-constrained suites at this dimension.'''
    return PROTOCOL_FE_PER_DIM * int(dim)