#!/bin/bash
#SBATCH --job-name=paper-export
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00

# The export of the paper's runs out of their pickles (campaign/paper_export.py), on a
# compute node: it reads every cell of the re-evaluation, runs three cells again to see
# whether the code regenerates them, and packs the large part for the data repository.
# Arguments go to the script:  sbatch campaign/paper_export.sbatch --fes-rerun ~/somewhere
# PAPER_RESULTS is the folder holding the results (default $HOME), EXPORT_OUT where the
# export goes (default ~/paper-export).

set -euo pipefail

for where in "${SLURM_SUBMIT_DIR:-.}" "$HOME/deapsleep2"; do
    if [ -f "$where/campaign/site.env" ]; then
        # shellcheck disable=SC1091
        source "$where/campaign/site.env"
        break
    fi
done
ROOT="${ROOT:-$HOME/deapsleep2}"
OUT="${EXPORT_OUT:-$HOME/paper-export}"
cd "$ROOT"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg

if [ -n "${MODULES:-}" ]; then
    # shellcheck disable=SC1091
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
    # shellcheck disable=SC2086
    module load ${MODULES}
fi
if [ -f "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-deapsleep2}"
fi

echo "=== $(date -Is)  export of the paper's runs  node $(hostname) ==="
status=0
python campaign/paper_export.py --results "${PAPER_RESULTS:-$HOME}" --out "$OUT" \
    --jobs "${SLURM_CPUS_PER_TASK:-1}" --reproduce "$@" || status=$?

# the data repository takes one file: the logbooks and archives are compressed already
cd "$OUT"
tar -cf paper-dataset.tar dataset
du -sh supplementary dataset paper-dataset.tar
echo "=== $(date -Is)  done (exit $status): see $OUT/supplementary/checks.txt ==="
exit $status
