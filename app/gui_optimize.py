import tkinter as tk
from tkinter import ttk, messagebox
import threading
from app.common import form, parameter_buttons, run
from app._fields import opt_FIELDS as FIELDS, opt_EXTRA_FIELDS as EXTRA_FIELDS

extra_params = {'args': []}

def window():
    '''Create and display the GUI window for optimization configuration.'''
    win = tk.Toplevel()
    win.title('Run optimization')

    entries = form(win, FIELDS)
    field_map = {f['label']: f['key'] for f in FIELDS}

    parameter_buttons(win, entries, extra_params, field_map, EXTRA_FIELDS,
                      len(FIELDS), 'baseconfig', 'optimize')

    def start_run():
        '''Start the optimization run in a separate thread.'''
        values = {f['key']: entries[f['label']].get() for f in FIELDS}

        required = [f['key'] for f in FIELDS if '*' in f['label']]
        missing = [k for k in required if not values[k]]
        if missing:
            messagebox.showwarning('Warning', f"Missing required fields: {', '.join(missing)}")
            return

        progress_win = tk.Toplevel()
        progress_win.title('Optimization Progress')
        ttk.Label(progress_win, text='Running optimization...').pack(padx=10, pady=10)
        progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(progress_win, variable=progress_var, maximum=100, length=300).pack(padx=10,
            pady=10)
        time_label = ttk.Label(progress_win, text='Estimated time: --:--:--')
        time_label.pack(padx=10, pady=5)

        args = [
            '--config', f"{values['problem_type']}.{values['problem_name']}",
            '-i',
            f"--version={values['version']}",
            f"--n_runs={values['n_runs']}",
            f"--ngen={values['ngen']}",
        ]
        if values.get('n_var'): args.append(f"--n_var={values['n_var']}")
        if values.get('algorithm'): args.append(f"--algorithm={values['algorithm']}")
        if values.get('constraints'): args.append(f"--constraints={values['constraints']}")
        if values.get('mechanisms'): args += ['--mechanisms', *values['mechanisms'].split()]
        if values.get('budget'): args.append(f"--budget={values['budget']}")
        if values.get('indD_rate'): args.append(f"--indD_rate={values['indD_rate']}")
        if values.get('popD_rate'): args.append(f"--popD_rate={values['popD_rate']}")
        args.extend(extra_params['args'])

        threading.Thread(
            target=run,
            args=('optimize', args, progress_var, progress_win, time_label),
            daemon=True
        ).start()

    ttk.Button(win, text='Run optimization', command=start_run).grid(row=len(FIELDS), column=0,
        padx=5, pady=5)
