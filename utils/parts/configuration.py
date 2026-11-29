import builtins
import pathlib
import random
import yaml
from utils.paths import CONFIG_DIR
from utils.parts.results import STAT_FUNCTIONS

converter = {
    float: ('attr_float', random.uniform),
    int: ('attr_int', random.randint),
    bool: ('attr_bool', random.randint)
}

def mergeconfig(base, custom):
    '''Merges nested configurations.'''
    merged = base.copy()
    for key, value in custom.items():
        if isinstance(value, dict) and key in merged:
            merged[key] = mergeconfig(merged[key], value)
        else:
            merged[key] = value
    return merged

def _resolve(params):
    '''Turn the textual entries of a merged configuration into objects.'''
    init = params.get('base', {}).get('initparams', {})
    evol = params.get('base', {}).get('evolparams', {})
    for key in ('ind_type', 'pop_type'):
        if isinstance(init.get(key), str):
            try:
                init[key] = getattr(builtins, init[key])
            except AttributeError:
                raise ValueError(f"Invalid type for '{key}': {init[key]}") from None
    if isinstance(evol.get('statparams'), list):
        evol['statparams'] = {n: STAT_FUNCTIONS[n] for n in evol['statparams']
                              if n in STAT_FUNCTIONS}
    return params

def load_yaml(config_path):
    '''Load a single YAML configuration file.'''
    with open(config_path, 'r') as f:
        return _resolve(yaml.safe_load(f))

def load_internal(probname, configtype='baseconfig', algorithm=None,
                  mechanisms=(), constraints=None):
    '''Build a configuration by layering, weakest first.'''
    root = pathlib.Path(CONFIG_DIR)
    probtype, _, name = probname.rpartition('.')

    if configtype != 'baseconfig':
        cfg = yaml.safe_load((root / 'evaldefaults.yaml').read_text())
        cfg.update(problem=name, probtype=probtype or 'single')
        extra = root / 'problems' / (probtype or 'single') / f'{name}.eval.yaml'
        return mergeconfig(cfg, yaml.safe_load(extra.read_text())) if extra.exists() else cfg

    problem = root / 'problems' / (probtype or 'single') / f'{name}.yaml'
    if not problem.exists():
        raise FileNotFoundError(f"No configuration for '{probname}'. Looked in: {problem}")
    prob = yaml.safe_load(problem.read_text())

    cfg = yaml.safe_load((root / 'defaults.yaml').read_text())
    alg = (algorithm or prob.get('base', {}).get('evolparams', {}).get('algorithm')
           or cfg['base']['evolparams']['algorithm'])
    layer = root / 'algorithms' / f'{alg}.yaml'
    if not layer.exists():
        raise FileNotFoundError(f"Unknown algorithm '{alg}'. Looked in: {layer}")
    cfg = mergeconfig(cfg, yaml.safe_load(layer.read_text()))
    for sub, names in (('mechanisms', mechanisms),
        ('constraints', [constraints] if constraints else [])):
        for n in names:
            cfg = mergeconfig(cfg, yaml.safe_load((root / sub / f'{n}.yaml').read_text()))
    cfg = _resolve(mergeconfig(cfg, prob))
    cfg['base']['evolparams']['algorithm'] = alg
    return cfg

def parse_extra_args(extra_args):
    '''Parse extra command-line arguments in the form.'''
    overrides = {}
    key = None
    for arg in extra_args:
        if arg.startswith('--'):
            key_part = arg[2:]
            if '=' in key_part:
                k, v = key_part.split('=', 1)
                overrides[k] = v
            else:
                key = key_part
        else:
            if key is not None:
                overrides[key] = arg
                key = None
            else:
                raise ValueError(f'Unexpected argument: {arg}')
    if key is not None:
        raise ValueError(f'Missing value for argument --{key}')
    return overrides

PROBLEM_KEYS = {'generator', 'instance', 'W', 'P', 'C', 'n_items', 'func_num'}

def apply_overrides(params, overrides):
    '''Apply command-line overrides to the params dictionary.'''
    for key_str, value_str in overrides.items():
        value = yaml.safe_load(value_str)

        if key_str in params and not isinstance(params[key_str], dict):
            params[key_str] = value
            continue

        base = params.setdefault('base', {})
        for sub in ('initparams', 'evolparams'):
            if key_str in base.get(sub, {}):
                base[sub][key_str] = value
                break
        else:
            if key_str in PROBLEM_KEYS or key_str in params.get('additional', {}):
                params.setdefault('additional', {})[key_str] = value
            else:
                base.setdefault('evolparams', {})[key_str] = value