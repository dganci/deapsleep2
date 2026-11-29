import re

METHOD_LABELS = {
    'base': 'Baseline',
    'idrop': 'IDrop',
    'pdrop': 'PDrop',
    'ipdrop1': 'I&PDrop1',
    'ipdrop2': 'I&PDrop2',
    'ipdrop3': 'I&PDrop3',
    'pdrop-e': 'PDrop (elitist)',
    'ipdrop1-e': 'I&PDrop1 (elitist)',
    'ipdrop3-e': 'I&PDrop3 (elitist)',
    'idrop-ht': 'IDrop (HT)',
    'ipdrop1-ht': 'I&PDrop1 (HT)',
    'ipdrop2-ht': 'I&PDrop2 (HT)',
    'ipdrop3-ht': 'I&PDrop3 (HT)',
    'ipdrop1-e-ht': 'I&PDrop1 (elitist, HT)',
    'ipdrop3-e-ht': 'I&PDrop3 (elitist, HT)',
    'm1': 'M1',
    'm2': 'M2',
    'idrop-sub-ipw': 'IDrop (corrected)',
    'idrop-sub-raw': 'IDrop (uncorrected)',
    'idrop-exp-raw': 'IDrop (mean)',
}

HOSTS = ('ga', 'de', 'lshade', 'nlshade-rsp', 'lsrtde', 'rdex', 'rde26', 'cmaes')
HOST_RE = '|'.join(HOSTS)

_VERSION = re.compile(
    rf'^(?:{HOST_RE})_(?P<method>.+?)'
    r'(?:_F\d+)?(?:_D\d+)?(?:_r\w+)?$', re.IGNORECASE)

_QUALIFIER = re.compile(r'_(?:F\d+|D\d+|r\w+)$', re.IGNORECASE)

def format_version(version):
    '''The readable name of a version, for tables and figures.'''
    name = str(version)
    m = _VERSION.match(name)
    method = m.group('method') if m else name
    while True:
        stripped = _QUALIFIER.sub('', method)
        if stripped == method:
            break
        method = stripped
    method = method.lower()

    if method in METHOD_LABELS:
        label = METHOD_LABELS[method]
        return label

    if method.startswith('abl-'):
        return method

    tokens = set(re.split(r'[^a-z0-9]+', method))
    if 'base' in tokens or 'baseline' in tokens:
        return 'Baseline'
    pop = bool(tokens & {'pdrop', 'popd', 'popdrop'})
    ind = bool(tokens & {'idrop', 'indd', 'inddrop'})
    pex = bool(tokens & {'pexempt', 'pex', 'popex'})
    if ind:
        label = ('I&PDrop3' if pop and pex else 'I&PDrop1' if pop
                 else 'I&PDrop2' if pex else 'IDrop')
        return label
    if pop:
        return 'PDrop'
    return version

def extract_params(params, required_keys, optional_keys):
    '''Extract required and optional parameters from a dictionary.'''
    if required_keys is None:
        required_keys = []
    if optional_keys is None:
        optional_keys = {}

    missing = [k for k in required_keys if k not in params]
    if missing:
        raise KeyError(f'Missing required key: {missing}')

    values = [params[k] for k in required_keys]
    values += [params.get(k, v) for k, v in optional_keys.items()]

    return tuple(values)