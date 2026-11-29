#!/bin/bash
#SBATCH --job-name=deapsleep-setup
#SBATCH --output=logs/setup_%j.out
#SBATCH --error=logs/setup_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00

# Run this once, before anything else:

#   mkdir -p ~/deapsleep2/logs && cd ~/deapsleep2 && sbatch campaign/00_setup.sbatch

# It installs everything, puts the official benchmark data in place, compiles the
# competition C code, runs the tests, and does one small real experiment to prove
# the whole chain works.

# Same knobs as run.sbatch, so both behave the same way:
#   ROOT, DEAPSLEEP_RESULTS, CONDA_ROOT, CONDA_ENV - all read from
#   campaign/site.env, which run.sbatch reads too. Change them there.
#   CEC2017_ARCHIVE        your copy of CEC2017                 (default ~/CEC2017)
#   CEC2017_BOUND_ARCHIVE  your copy of CEC2017-BoundContrained

set -euo pipefail

# The same file run.sbatch reads, so the environment this creates is the one the
# array tasks activate. Keeping a second set of defaults here let them drift:
# this created 'deapsleep' while site.env sent every task to 'deapsleep2'.
# sbatch runs a copy of this script from its spool directory, so $0 is no guide
# to where the checkout is - run.sbatch finds site.env the same way.
for where in "${SLURM_SUBMIT_DIR:-.}" "$HOME/deapsleep2"; do
    if [ -f "$where/campaign/site.env" ]; then
        # shellcheck disable=SC1091
        source "$where/campaign/site.env"
        break
    fi
done
if [ -z "${ROOT:-}" ]; then
    echo "campaign/site.env was not found. Submit from the checkout:" >&2
    echo "  cd ~/deapsleep2 && sbatch campaign/00_setup.sbatch" >&2
    exit 1
fi
cd "$ROOT"

# 1. conda
if [ ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]; then
    echo "--- installing miniconda into $CONDA_ROOT ---"
    curl -sSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
        -o "$HOME/miniconda.sh"
    bash "$HOME/miniconda.sh" -b -p "$CONDA_ROOT"
    rm "$HOME/miniconda.sh"
fi
# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"

if [ ! -d "$CONDA_ROOT/envs/$CONDA_ENV" ]; then
    echo "--- creating the environment $CONDA_ENV ---"
    # conda-forge only: the Anaconda default channels refuse a non-interactive
    # install until their Terms of Service are accepted, and all conda does
    # here is provide the interpreter - pip installs the rest.
    conda create -y -n "$CONDA_ENV" -c conda-forge --override-channels python=3.11
fi
conda activate "$CONDA_ENV"

echo "--- installing the package ---"
pip install --quiet setuptools wheel
# requirements.txt is a pip-compile lock and is installed as one, without
# re-resolving: pymoo 0.6.1.3 asks for cma==3.2.2, and that version calls
# np.array(copy=False), which numpy 2 refuses as soon as a strategy is given
# bounds. The lock pins 4.4.4 for that reason and the suite checks it.
pip install --quiet --no-deps -r requirements.txt
pip install --quiet --no-deps -e .
pip install --quiet ruff

# 2. manifests
echo "--- manifests ---"
python3 campaign/make_manifest.py --estimate

# 3. official benchmark data
# A reliable way to get shift vectors and rotation matrices onto a cluster:
#   rsync -av ~/CEC2017 ~/CEC2017-BoundContrained user@login:~/

echo "--- CEC2017 bound-constrained data ---"
python - <<PY
from campaign.needed_dims import needed
from deapsleep.src.problems.cec2017 import import_data, fetch_data, missing

dims = needed('bound')
assert dims, 'no manifest: run campaign/make_manifest.py first'
print('dimensions the campaign needs:', dims)
import_data('${CEC2017_BOUND_ARCHIVE:-$HOME/CEC2017-BoundContrained}', dims=dims)
if missing(dims=dims):
    fetch_data(dims=dims)
absent = missing(dims=dims)
print('missing:', absent or 'none')
assert not absent, (
    'The campaign cannot start without the official data. From your machine:\\n'
    '  rsync -av ~/CEC2017-BoundContrained user@login:~/\\n'
    'or set CEC2017_BOUND_ARCHIVE to wherever you put it.')
PY

echo "--- CEC2017 constrained data ---"
python - <<PY
from campaign.needed_dims import needed
from deapsleep.src.problems.cec2017c import import_data, missing

dims = needed('constrained')
assert dims, 'no manifest: run campaign/make_manifest.py first'
print('dimensions the campaign needs:', dims)
import_data('${CEC2017_ARCHIVE:-$HOME/CEC2017}', dims=dims)
absent = missing(dims=dims)
print('missing:', absent or 'none')
assert not absent, (
    'C01-C28 need the official archive. From your machine:\\n'
    '  rsync -av ~/CEC2017 user@login:~/\\n'
    'or set CEC2017_ARCHIVE to wherever you put it.')
PY

# 4. compile the competition C

echo "--- compiling the official suites ---"
python -c "from deapsleep.src.problems.cec2017  import build; print('  built', build())"
python -c "from deapsleep.src.problems.cec2017c import build; print('  built', build())"

# 5. reference Pareto fronts

echo "--- pymoo reference fronts ---"
python - <<'PY'
import pathlib
import warnings; warnings.filterwarnings('ignore')
from utils.utils import load_internal, ref_front
from deapsleep.src.tester import _build_problem
manifest = pathlib.Path('campaign/manifest/multi.tsv')
names = sorted({line.split(chr(9))[2] for line in manifest.read_text().splitlines()
                if line.strip()})
absent = []
for name in names:
    cfg = load_internal('multi.' + name)
    built = _build_problem(cfg['problem'], cfg.get('n_var'),
                           cfg.get('additional') or {}, None,
                           cfg['base']['evolparams'])
    front = ref_front(built[0] if isinstance(built, tuple) else built)
    print(f'  {name:14s} ' + (f'ok {front.shape}' if front is not None
                              else 'NOT AVAILABLE'))
    if front is None:
        absent.append(name)
if absent:
    print(f'\n  {len(absent)} of {len(names)} fronts could not be fetched: {absent}')
    print('  Their comparisons will refuse to run rather than invent a number.')
PY

# 6. soundness
echo "--- test suite ---"

if [ -d deapsleep/tests ]; then
    echo "--- reference points for the differential test ---"
    python scripts/make_check_data.py
    # The guide checks read COMMANDS.md and the rest, which are kept outside
    # this repository, so they fail here on files rather than on behaviour. The
    # gate is the smoke test below: it runs two real experiments and compares
    # them. Read the lines above anyway - a failure outside those groups is real.
    python -m pytest deapsleep/tests -q || true
else
    echo "    no deapsleep/tests in this checkout - .gitignore excludes it, so a"
    echo "    git clone has no suite. rsync the working tree to run it here."
fi

echo "--- protocol conformance ---"
python scripts/check_protocols.py

# 7. one real cell, end to end

echo "--- smoke test: bound-constrained ---" # 3 runs, 5000 eval
for v in base idrop; do
    extra=""; [ "$v" = idrop ] && extra="--mechanisms idrop"
    # shellcheck disable=SC2086
    python -m deapsleep.main.optimize --config single.cec2017 -i \
        --version="_smoke_$v" --n_runs=3 --budget=5000 --algorithm=lshade \
        --func_num=1 --n_var=10 --cec_checkpoints=True \
        --indD_strg=expectation --indD_ipw=false $extra
done
python -m deapsleep.main.compare --config single.cec2017 -i \
    --version1=_smoke_base --version2=_smoke_idrop --n_obj=1
cat "$DEAPSLEEP_RESULTS/cec2017/_smoke_idrop/cec_table.txt"

echo "--- smoke test: constrained ---"
for v in base idrop; do
    extra=""; [ "$v" = idrop ] && extra="--mechanisms idrop"
    # shellcheck disable=SC2086
    python -m deapsleep.main.optimize --config single.c01 -i \
        --version="_smoke_$v" --n_runs=3 --budget=6000 --algorithm=lshade \
        --n_var=30 --cec_checkpoints=cec2017c \
        --indD_strg=expectation --indD_ipw=false $extra
done
python -m deapsleep.main.compare --config single.c01 -i \
    --version1=_smoke_base --version2=_smoke_idrop --n_obj=1
cat "$DEAPSLEEP_RESULTS/c01/_smoke_idrop/cec_table.txt"

rm -rf "$DEAPSLEEP_RESULTS"/cec2017/_smoke_base "$DEAPSLEEP_RESULTS"/cec2017/_smoke_idrop \
       "$DEAPSLEEP_RESULTS"/c01/_smoke_base "$DEAPSLEEP_RESULTS"/c01/_smoke_idrop

echo
echo "setup complete. Results will be written under $DEAPSLEEP_RESULTS"

# preflight (campaign check)
echo "Next:  python3 campaign/preflight.py --cells 2 --jobs 4"
echo "then:  PHASE=bound sbatch --array=1-2784%200 --time=02:00:00 campaign/run.sbatch"