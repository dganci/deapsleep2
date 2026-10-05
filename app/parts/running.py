import os
import re
import subprocess
import sys
import traceback
import tkinter as tk
from tkinter import messagebox, ttk
from utils.paths import ROOT

MODULE_LABELS = {
    'optimize': 'Optimization',
    'compare': 'Comparison',
    'plot': 'Plotting'
}

def show_traceback(title, text):
    '''Show a window with a scrollable text area containing the traceback or log.'''
    win = tk.Toplevel()
    win.title(title)
    win.geometry('900x550')

    win.rowconfigure(0, weight=1)
    win.columnconfigure(0, weight=1)

    frame = ttk.Frame(win)
    frame.grid(row=0, column=0, sticky='nsew')

    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)

    yscroll = ttk.Scrollbar(frame, orient='vertical')
    xscroll = ttk.Scrollbar(frame, orient='horizontal')

    txt = tk.Text(
        frame,
        wrap='none',
        font=('Courier New', 10),
        yscrollcommand=yscroll.set,
        xscrollcommand=xscroll.set
    )

    yscroll.config(command=txt.yview)
    xscroll.config(command=txt.xview)

    txt.grid(row=0, column=0, sticky='nsew')
    yscroll.grid(row=0, column=1, sticky='ns')
    xscroll.grid(row=1, column=0, sticky='ew')

    txt.insert('1.0', text)
    txt.config(state='disabled')

    btn_frame = ttk.Frame(win)
    btn_frame.grid(row=1, column=0, sticky='ew', pady=5)

    ttk.Button(btn_frame, text='Close', command=win.destroy).pack(pady=2)

def run(
        module_name,
        args,
        progress_var,
        progress_win,
        time_label):
    '''Executes a deapsleep module as a subprocess, updating the progress bar and ETA label.'''
    label = MODULE_LABELS.get(module_name, module_name)

    def ui(delay, fn, *a):
        '''Schedule a callback on the Tk main thread, unless the window is gone.'''
        try:
            progress_win.after(delay, fn, *a)
        except tk.TclError:
            pass

    def on_done(returncode, output):
        progress_win.destroy()
        if returncode == 0:
            messagebox.showinfo('Done', f'{label} finished successfully!')
        elif returncode < 0:
            messagebox.showinfo('Stopped', f'{label} stopped.')
        else:
            show_traceback(f'{label} failed', output)

    def on_error(tb):
        progress_win.destroy()
        messagebox.showerror('Error', f"{label} failed:\n\nTraceback:\n{tb}")

    out = []
    try:
        cmd = [sys.executable, '-m', f'deapsleep.main.{module_name}', *args]
        env = {**os.environ, 'PYTHONPATH': ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')}
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=ROOT, env=env
        )
        ui(0, lambda: ttk.Button(progress_win, text='Stop',
                                 command=process.terminate).pack(pady=(0, 8)))
        ui(0, lambda: progress_win.protocol('WM_DELETE_WINDOW', process.terminate))

        for line in process.stdout:
            line = line.strip()
            out.append(line)
            match = re.search(r'(\d+)%', line)
            if match:
                ui(0, progress_var.set, int(match.group(1)))

            match_eta = re.search(r'<(\d+):(\d+)(?::(\d+))?', line)
            if match_eta:
                hrs, mins, secs = map(int, match_eta.groups(default='0'))
                eta = f'Estimated time: {hrs:02d}:{mins:02d}:{secs:02d}'
                ui(0, lambda t=eta: time_label.config(text=t))

        process.wait()
        ui(0, on_done, process.returncode, "\n".join(out[-300:]))

    except Exception:
        ui(0, on_error, traceback.format_exc())
