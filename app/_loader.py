from pathlib import Path
import tkinter as tk
import yaml
from tkinter import messagebox
from utils.paths import CONFIG_DIR
from utils.utils import load_internal

EXCLUDED = {'ind_type', 'pop_type', 'statparams', 'weights', 'dirname', 'problem', 'probtype'}
KEY_ALIASES = {'problem': 'problem_name', 'probtype': 'problem_type'}

def _layer_keys() -> set:
    '''The keys the algorithm, mechanism and constraint layers supply on their own.'''
    keys = set()
    for sub in ('algorithms', 'mechanisms', 'constraints'):
        for f in (Path(CONFIG_DIR) / sub).glob('*.yaml'):
            base = (yaml.safe_load(f.read_text()) or {}).get('base', {})
            keys |= set(base.get('evolparams', {})) | set(base.get('initparams', {}))
    return keys

LAYER_KEYS = _layer_keys()

def config_to_gui(probname, probtype, entries, extra_params, field_map, extra_fields, configtype):
    '''Load configuration parameters and populate GUI fields accordingly.'''
    if not probname or not probtype:
        messagebox.showwarning('Warning', 'Please enter a problem name and type first.')
        return

    try:
        params = load_internal(f'{probtype}.{probname}', configtype=configtype)
        base = params.get('base', {})
        evol = base.get('evolparams', {})
        init = base.get('initparams', {})
        additional = params.get('additional', {})

        toplevel = {k: v for k, v in params.items() if not isinstance(v, dict)}
        extras = {**toplevel, **init, **evol, **additional}

        guivals = {KEY_ALIASES.get(k, k): v for k, v in extras.items()}
    except FileNotFoundError:
        messagebox.showerror('Error', f"No configuration found for problem '{probname}'")
        return
    except Exception as e:
        messagebox.showerror('Error', f'Failed to load config:\n{e}')
        return

    for label, key in field_map.items():
        if key in guivals and guivals[key] is not None and label in entries:
            entry = entries[label]
            entry.delete(0, tk.END)
            entry.insert(0, str(guivals[key]))

    shown = set(field_map.values())
    curated = {ef['key'] for ef in extra_fields}
    excluded = EXCLUDED | (LAYER_KEYS - curated)
    updated_extras = []
    seen = set()

    for ef in list(extra_fields) + [{'key': k} for k in additional]:
        key = ef['key']
        if key in excluded or key in shown or key in seen:
            continue
        seen.add(key)
        val = extras.get(key, ef.get('default'))
        if val not in (None, ''):
            updated_extras.append(f'--{key}={val}')

    for key, val in extras.items():
        if key in excluded or key in shown or key in seen or KEY_ALIASES.get(key) in shown:
            continue
        if val not in (None, ''):
            updated_extras.append(f'--{key}={val}')

    extra_params['args'].clear()
    extra_params['args'].extend(sorted(updated_extras))
