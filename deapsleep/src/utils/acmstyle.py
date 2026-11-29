'''The typeface ACM journals are set in, for every figure this package draws.'''

import shutil
import subprocess
import textwrap
import warnings

import matplotlib as mpl
import numpy as np

ACM_PREAMBLE = '\n'.join((
    r'\usepackage[tt=false, type1=true]{libertine}',
    r'\usepackage[varqu]{zi4}',
    r'\usepackage[libertine]{newtxmath}',
))

SIZES = {
    'font.size': 18,
    'axes.titlesize': 20,
    'axes.labelsize': 18,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 15,
    'legend.title_fontsize': 16,
    'figure.titlesize': 22,
}

LAYOUT = {
    'figure.constrained_layout.use': True,
    'figure.constrained_layout.h_pad': 0.06,
    'figure.constrained_layout.w_pad': 0.06,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'axes.axisbelow': True,
    'legend.framealpha': 0.9,
    'legend.borderaxespad': 0.4,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
}

PGF_PARAMS = {
    'pgf.texsystem': 'pdflatex',
    'pgf.rcfonts': False,
    'pgf.preamble': ACM_PREAMBLE,
}

LATEX_PARAMS = {
    'text.usetex': True,
    'text.latex.preamble': ACM_PREAMBLE,
    'font.family': 'serif',
    **PGF_PARAMS,
    **LAYOUT,
    **SIZES,
}

FALLBACK_PARAMS = {
    'text.usetex': False,
    'font.family': 'serif',
    'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    **LAYOUT,
    **SIZES,
}

INSTALL_HINT = (
    'apt install texlive-latex-extra texlive-fonts-extra cm-super dvipng   (or '
    'conda install -c conda-forge texlive-core)')

_state: str | None = None


def _latex_can_typeset_acm() -> tuple[bool, str]:
    '''Not "is there a latex binary" but "can it typeset acmart's preamble".'''
    for tool in ('latex', 'dvipng'):
        if shutil.which(tool) is None:
            return False, f'{tool} is not on PATH'
    doc = textwrap.dedent(r'\documentclass{article}' + '\n' + ACM_PREAMBLE + '\n'
                          + r'\begin{document}x $y$\end{document}' + '\n')
    try:
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'probe.tex'
            src.write_text(doc, encoding='utf-8')
            done = subprocess.run(
                ['latex', '-interaction=nonstopmode', '-halt-on-error', src.name],
                cwd=tmp, capture_output=True, text=True, check=False, timeout=120)
        if done.returncode != 0:
            said = [ln.strip() for ln in done.stdout.splitlines()
                    if 'not found' in ln or 'LaTeX Error' in ln]
            return False, (said[0] if said
                           else 'latex cannot typeset the acmart preamble')
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f'{type(exc).__name__}: {exc}'
    return True, ''


def use_acm_style(force: str | None = None) -> str:
    '''Configure matplotlib for ACM TELO. Returns 'latex' or 'fallback'.'''
    global _state
    if force is None and _state is not None:
        _apply(_state)
        return _state

    if force in ('latex', 'fallback'):
        ok, why = force == 'latex', 'requested'
    else:
        ok, why = _latex_can_typeset_acm()

    _state = 'latex' if ok else 'fallback'
    _apply(_state)
    if not ok and force is None:
        warnings.warn(
            f'Figures are NOT in the ACM TELO typeface: {why}. They are being '
            f'drawn in STIX, which is Times-like but is not Linux Libertine. '
            f'Install a TeX with the acmart fonts:  {INSTALL_HINT}',
            RuntimeWarning, stacklevel=2)
    return _state


def _apply(state: str) -> None:
    mpl.rcParams.update(LATEX_PARAMS if state == 'latex' else FALLBACK_PARAMS)


def ensure() -> str:
    '''Decide once, at the first figure - not at import.'''
    return _state or use_acm_style()


def theme(seaborn_style: str = 'whitegrid') -> None:
    '''A seaborn theme that keeps the typeface.'''
    import seaborn as sns
    sns.set_theme(style=seaborn_style)
    _apply(_state or use_acm_style())


_SPECIAL = (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'),
            ('$', r'\$'), ('#', r'\#'), ('_', r'\_'), ('{', r'\{'),
            ('}', r'\}'), ('~', r'\textasciitilde{}'),
            ('^', r'\textasciicircum{}'))


def escape(text: str) -> str:
    '''Escape a label for whichever renderer is actually configured.'''
    if not mpl.rcParams.get('text.usetex'):
        return text
    if '\\' in text:
        return text
    for char, replacement in _SPECIAL:
        text = text.replace(char, replacement)
    return text


#: extensions the pgf backend can write. Anything else - a png for a slide -
#: goes through the ordinary backend.
VECTOR = ('.pdf', '.pgf')


def save(fig, path, **kwargs):
    '''Write a figure, through LaTeX itself when the target is vector.'''
    import pathlib as _pathlib

    path = _pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _state == 'latex' and path.suffix.lower() in VECTOR:
        # The pgf backend hands the whole figure to pdflatex, so the text is set
        # by the same engine and the same preamble as the body of the article,
        # rather than by matplotlib's own usetex path. Per call, not globally:
        # the launcher draws to a Tk canvas and must keep its own backend.
        kwargs.setdefault('backend', 'pgf')
    fig.savefig(path, **kwargs)
    return path


def is_acm() -> bool:
    '''Whether the current rcParams really are the journal's typeface.'''
    family = mpl.rcParams.get('font.family')
    family = family[0] if isinstance(family, (list, tuple)) and family else family
    return (bool(mpl.rcParams.get('text.usetex'))
            and 'libertine' in str(mpl.rcParams.get('text.latex.preamble', ''))
            and family == 'serif'
            and all(mpl.rcParams.get(k) == v for k, v in SIZES.items()))


def number(value, digits: int = 4) -> str:
    '''A number as a figure should print it.'''
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(v):
        return 'NaN'
    if np.isinf(v):
        sign = '-' if v < 0 else ''
        return (rf'${sign}\infty$' if mpl.rcParams.get('text.usetex')
                else f'{sign}inf')
    if v == 0:
        return '0'
    magnitude = abs(v)
    if 1e-3 <= magnitude < 1e5:
        text = f'{v:.{digits}g}'
    else:
        text = f'{v:.{max(1, digits - 1)}e}'
        mantissa, exponent = text.split('e')
        mantissa = mantissa.rstrip('0').rstrip('.')
        power = int(exponent)
        if mpl.rcParams.get('text.usetex'):
            return rf'${mantissa} \times 10^{{{power}}}$'
        text = f'{mantissa}e{power:+03d}'
    return text
