import tkinter as tk
from tkinter import ttk
from app._loader import config_to_gui
from app._tooltip import Tooltip
from app.parts.extra_window import open_extra_params
from app.parts.running import (  # noqa: F401
    MODULE_LABELS, run, show_traceback,
)

def form(win, fields, key='label'):
    '''One labelled entry per field, with its tooltip and its default.'''
    entries = {}
    for row, field in enumerate(fields):
        tk.Label(win, text=field['label']).grid(row=row, column=0, sticky='w',
                                                padx=5, pady=5)
        entry = ttk.Entry(win, width=20)
        entry.grid(row=row, column=1, sticky='we', padx=5, pady=5)
        if field.get('default') is not None:
            entry.insert(0, str(field['default']))
        entries[field[key]] = entry
        if field.get('tooltip'):
            Tooltip(entry, field['tooltip'])
    return entries

def parameter_buttons(win, entries, extra_params, field_map, extra_fields,
                      n_fields, configtype, gui_type):
    '''The two buttons a parameter window carries, which both windows wrote out.'''
    ttk.Button(
        win,
        text='Load basic configuration',
        command=lambda: config_to_gui(
            entries['Problem name*'].get().strip(),
            entries['Problem type (single or multi)*'].get().strip(),
            entries, extra_params, field_map, extra_fields,
            configtype=configtype,
        ),
    ).grid(row=1, column=2, padx=5, pady=5)

    ttk.Button(
        win,
        text='Extra parameters...',
        command=lambda: open_extra_params(win, {}, extra_params,
                                          gui_type=gui_type, tooltips={}),
    ).grid(row=n_fields, column=1, padx=5, pady=5)