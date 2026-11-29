import os
import pathlib
import subprocess

SOURCES = {
    'rdex': ('https://github.com/SichenTao/IEEE-CEC-2025-Competition-RDEx-Series',
             'RDEx_SOP/code/rdex-sop'),
    'rde26': ('https://github.com/SichenTao/RDE26-SOP', 'code/rde26-sop/src'),
}

#: RDEx ships a benchmark harness rather than a library,
#: so its own main is renamed and this one takes its place.
HARNESS = r'''
int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: func D budget seed\n"); return 2; }
    int func_num = atoi(argv[1]);
    GNVars   = atoi(argv[2]);
    MaxFEval = atoi(argv[3]);
    unsigned s = (unsigned)atoi(argv[4]);
    generator_uni_i.seed(s);       generator_uni_r.seed(s + 100);
    generator_norm.seed(s + 200);  generator_uni_i_3.seed(s + 300);
    generator_cachy.seed(s + 400); srand(s);
    globalbestinit = false; LastFEcount = 0; NFEval = 0;
    fopt = 100.0 * func_num;
    Optimizer OptZ;
    OptZ.Initialize(18 * GNVars, GNVars, func_num, 1);
    OptZ.MainCycle();
    printf("%.17g\n", globalbest - fopt);
    OptZ.Clean();
    return 0;
}
'''

RDE26_FILES = ('rdex_sop.cpp', 'rdex_sop.h', 'rdex_sop_cli.cpp', 'problem_bridge.h',
               'problem_bridge.cpp', 'cec17_func.cpp', 'cec17_test_func.cpp',
               'malloc.h')

def source_of(host: str) -> pathlib.Path:
    '''The checkout to build from, named by RDE_SOURCE_RDEX or RDE_SOURCE_RDE26.'''
    key = f'RDE_SOURCE_{host.upper()}'
    where = os.environ.get(key)
    if not where:
        repo, sub = SOURCES[host]
        raise SystemExit(
            f'{key} is not set, and {host} is generated from the authors  code.\n'
            f'  git clone {repo}\n'
            f'  export {key}=<checkout>/{sub}')
    return pathlib.Path(where).expanduser()

def work_of(host: str) -> pathlib.Path:
    '''Where the binary is built.'''
    root = os.environ.get('RDE_REFERENCE_DIR',
                          str(pathlib.Path.home() / '.cache' / 'rde-reference'))
    return pathlib.Path(root).expanduser() / host

def inputs_of(host: str, source: pathlib.Path) -> list:
    '''The authors' files this host is compiled from.'''
    names = ('RDEx.cpp', 'cec17_test_func.cpp') if host == 'rdex' else RDE26_FILES
    return [source / name for name in names]

def build(host: str, source=None, work=None) -> pathlib.Path:
    '''Compile the authors' code once.'''
    source = pathlib.Path(source) if source else source_of(host)
    work = pathlib.Path(work) if work else work_of(host)
    binary = work / host
    units = inputs_of(host, source)
    if binary.exists():
        newest = max((f.stat().st_mtime for f in units if f.exists()), default=0.0)
        if newest <= binary.stat().st_mtime:
            return binary
    work.mkdir(parents=True, exist_ok=True)

    if host == 'rdex':
        text = (source / 'RDEx.cpp').read_text(encoding='utf-8', errors='ignore')
        if text.count('int main(int argc, char** argv)') != 1:
            raise SystemExit('RDEx.cpp no longer has the main this patch renames')
        text = text.replace('int main(int argc, char** argv)',
                            'int rdex_original_main(int argc, char** argv)')
        text = text.replace('unsigned globalseed = unsigned(time(NULL));',
                            'unsigned globalseed = 2024;')
        (work / 'harness.cpp').write_text(text + HARNESS, encoding='utf-8')
        (work / 'cec17_test_func.cpp').write_bytes(
            (source / 'cec17_test_func.cpp').read_bytes())
        units = ['harness.cpp']
    else:
        for name in RDE26_FILES:
            (work / name).write_bytes((source / name).read_bytes())
        units = ['rdex_sop_cli.cpp', 'rdex_sop.cpp', 'problem_bridge.cpp',
                 'cec17_func.cpp']

    root = pathlib.Path(__file__).resolve().parents[2]
    data = root / 'deapsleep/src/problems/cec2017/input_data'
    if not data.is_dir():
        raise SystemExit(f'the authors  binaries read the official CEC2017 data '
                         f'beside themselves, and it is not at {data}')
    link = work / 'input_data'
    if link.is_symlink() and not link.exists():
        link.unlink()          # a checkout that moved leaves this pointing nowhere
    if not link.exists():
        link.symlink_to(data)
    subprocess.run(['g++', '-O2', '-w', '-std=c++14', '-o', str(binary), *units],
                   cwd=work, check=True)
    return binary

def error(host: str, func: int, dim: int, budget: int, seed: int) -> float:
    '''One run of the authors' binary, returning the error the tables report.'''
    binary, work = build(host), work_of(host)
    if host == 'rdex':
        args = [str(binary), str(func), str(dim), str(budget), str(seed)]
        out = subprocess.run(args, cwd=work, capture_output=True, text=True,
                             check=True).stdout
        return float(out.strip().splitlines()[-1])

    args = [str(binary), str(func), str(seed), str(budget), str(dim),
            '-100', '100', '.']
    out = subprocess.run(args, cwd=work, capture_output=True, text=True,
                         check=True).stdout
    rows = [line.split('\t') for line in out.strip().splitlines()]
    here = [r for r in rows if int(r[0]) == budget]
    if not here:
        raise SystemExit(f'the {host} trace has no row at {budget} evaluations')
    return float(here[0][1])

def runner(host: str):
    '''A RUNNERS-shaped callable: the raw objective.'''
    def run(problem, dim, budget, seed):
        if host == 'rde26' and dim != 30:
            raise SystemExit(
                'the rde26 entry point passes N = 435 whatever the dimension, so '
                'its reference is only comparable at the D = 30 the competition '
                f'ran; asked for D = {dim}')
        return error(host, int(problem.func_num), dim, budget, seed) + problem.f_star
    return run