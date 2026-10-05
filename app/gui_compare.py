import tkinter as tk
from tkinter import ttk, messagebox
import threading
from app.common import form, parameter_buttons, run
from app._fields import comp_FIELDS as FIELDS, comp_EXTRA_FIELDS as EXTRA_FIELDS

extra_params = {'args': []}

def window():
    '''Create and display the GUI window for comparison configuration.'''
    win = tk.Toplevel()
    win.title('Run Comparison')

    entries = form(win, FIELDS)
    field_map = {f['label']: f['key'] for f in FIELDS}

    parameter_buttons(win, entries, extra_params, field_map, EXTRA_FIELDS,
                      len(FIELDS), 'evalconfig', 'compare')

    def start_run():
        '''Start the comparison run in a separate thread.'''
        values = {f['key']: entries[f['label']].get().strip() for f in FIELDS}

        required = [f['key'] for f in FIELDS if '*' in f['label']]
        missing = [k for k in required if not values[k]]
        if missing:
            messagebox.showwarning('Warning', f"Missing required fields: {', '.join(missing)}")
            return

        progress_win = tk.Toplevel()
        progress_win.title('Comparison Progress')
        ttk.Label(progress_win,
                  text=f"Comparing {values['version1']} vs "
                       f"{values['version2']}...").pack(padx=10, pady=10)
        progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(progress_win, variable=progress_var, maximum=100, length=300).pack(padx=10,
            pady=10)
        time_label = ttk.Label(progress_win, text='Estimated time: --:--:--')
        time_label.pack(padx=10, pady=5)

        args = [
            '--config', f"{values['problem_type']}.{values['problem_name']}",
            '-i',
            f"--version1={values['version1']}",
            f"--version2={values['version2']}",
        ]
        args.extend(extra_params['args'])

        threading.Thread(
            target=run,
            args=('compare', args, progress_var, progress_win, time_label),
            daemon=True
        ).start()

    ttk.Button(win, text='Run comparison', command=start_run).grid(row=len(FIELDS)+1, column=0,
        columnspan=2, pady=10)
