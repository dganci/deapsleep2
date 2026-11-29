#!/bin/bash
#SBATCH --job-name=deapsleep2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00

# jobs are executed parallely; one job per core

set -euo pipefail

# inputs

if [ -z "${PHASE:-}" ]; then
    echo "PHASE is not set. It chooses which part of the campaign to run." >&2
    echo "Try:  ./campaign/submit.sh bound   (it counts the lines itself)" >&2
    echo "Available:" >&2
    ls "${MANIFEST_DIR:-campaign/manifest}"/*.tsv 2>/dev/null \
        | sed 's|.*/|    |; s|\.tsv||' >&2
    exit 1
fi

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "SLURM_ARRAY_TASK_ID is not set, so there is no line to read." >&2
    echo "This script must be submitted as an array job:  sbatch --array=1-N ..." >&2
    echo "To try one cell by hand:  SLURM_ARRAY_TASK_ID=1 bash campaign/run.sbatch" >&2
    exit 1
fi

for where in "${SLURM_SUBMIT_DIR:-.}" "$HOME/deapsleep2"; do
    if [ -f "$where/campaign/site.env" ]; then
        # shellcheck disable=SC1091
        source "$where/campaign/site.env"
        break
    fi
done

ROOT="${ROOT:-$HOME/deapsleep2}"
export DEAPSLEEP_RESULTS="${DEAPSLEEP_RESULTS:-$HOME/deapsleep2-results}"
cd "$ROOT"

MANIFEST_DIR="${MANIFEST_DIR:-campaign/manifest}"
MANIFEST="${MANIFEST_DIR}/${PHASE}.tsv"
if [ ! -f "$MANIFEST" ]; then
    echo "No such phase: $PHASE (looked for $MANIFEST)." >&2
    echo "Generate the manifests first:  python3 campaign/make_manifest.py" >&2
    echo "Available in ${MANIFEST_DIR}:" >&2
    ls "${MANIFEST_DIR}"/*.tsv 2>/dev/null | sed 's|.*/|    |; s|\.tsv||' >&2
    exit 1
fi

TOTAL=$(grep -c '' "$MANIFEST")
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
if [ -z "$LINE" ]; then
    echo "Task ${SLURM_ARRAY_TASK_ID} has no line: $MANIFEST has $TOTAL." >&2
    echo "Use  --array=1-${TOTAL}  for this phase." >&2
    exit 1
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

if [ -n "${MODULES:-}" ]; then
    # shellcheck disable=SC1091
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
    # shellcheck disable=SC2086
    module load ${MODULES}
fi

if [ -f "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-deapsleep}"
fi

# cell
# cols: phase, config, folder, version, algorithm, method, runs, budget, seed, extra args

IFS=$'\t' read -r phase problem folder version host mech runs budget SEED extra <<<"$LINE"
[ "$mech"  = '-' ] && mech=''
[ "$extra" = '-' ] && extra=''

echo "=== $(date -Is)  task ${SLURM_ARRAY_TASK_ID} of ${TOTAL}  node $(hostname) ==="
echo "    phase=$phase problem=$problem version=$version host=$host mech=${mech:-none}"
echo "    seed=$SEED budget=$budget runs=$runs"

# the seed comes from the manifest, not from the task number

set -f
if [ "$phase" = "comparisons" ]; then
    # in this phase the 'mech' column holds the baseline to compare against
    # shellcheck disable=SC2086
    python -m deapsleep.main.compare --config "$problem" -i \
        --version1="$mech" --version2="$version" $extra
    python -m deapsleep.main.plot --problem "$folder" --version "$version" -i
else
    MECH=()
    [ -n "$mech" ] && MECH=(--mechanisms "$mech")
    # shellcheck disable=SC2086
    python -m deapsleep.main.optimize --config "$problem" -i \
        --version="$version" --n_runs="$runs" --budget="$budget" \
        --algorithm="$host" --seed="$SEED" ${MECH[@]+"${MECH[@]}"} $extra
fi
set +f

echo "=== $(date -Is)  end of task ${SLURM_ARRAY_TASK_ID} ==="
