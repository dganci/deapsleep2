#!/bin/bash

# Submit one phase, or one block of it. Examples:
#   ./campaign/submit.sh bound                     the whole phase
#   ./campaign/submit.sh bound --dry-run           print the sbatch line, submit nothing
#   ./campaign/submit.sh bound --array 1-200       only those lines
#   ./campaign/submit.sh bound --time 04:00:00     override the phase's limit
#   ./campaign/submit.sh bound --manifest campaign/manifest/only-hosts-rde26-rdex

# From a manifest, e.g.:
#   python campaign/make_manifest.py --hosts rdex rde26 --dims 30 \
#          --mechanisms idrop pdrop --phases bound comparisons

set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source campaign/site.env

PHASE="${1:-}"
shift || true
if [ -z "$PHASE" ]; then
    echo "usage: $0 <phase> [--dry-run] [--array A-B] [--time HH:MM:SS]" >&2
    echo "                  [--manifest DIR] [--concurrent N] [sbatch options...]" >&2
    echo >&2
    echo "phases:" >&2
    ls campaign/manifest/*.tsv 2>/dev/null | sed 's|.*/|    |; s|\.tsv||' >&2
    exit 1
fi

MANIFEST_DIR="${MANIFEST_DIR:-campaign/manifest}"
ARRAY=""
TIME=""
DRY=0
PASS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)    DRY=1; shift ;;
        --array)      ARRAY="$2"; shift 2 ;;
        --time)       TIME="$2"; shift 2 ;;
        --manifest)   MANIFEST_DIR="$2"; shift 2 ;;
        --concurrent) MAX_CONCURRENT="$2"; shift 2 ;;
        *)            PASS+=("$1"); shift ;;
    esac
done

MANIFEST="${MANIFEST_DIR}/${PHASE}.tsv"
if [ ! -f "$MANIFEST" ]; then
    echo "No such phase here: $MANIFEST" >&2
    echo "Write the manifests first:  python campaign/make_manifest.py" >&2
    exit 1
fi
TOTAL=$(grep -c '' "$MANIFEST")
[ "$TOTAL" -gt 0 ] || { echo "$MANIFEST is empty." >&2; exit 1; }

if [ -z "$ARRAY" ]; then
    ARRAY="1-${TOTAL}%${MAX_CONCURRENT}"
elif [[ "$ARRAY" != *%* ]]; then
    ARRAY="${ARRAY}%${MAX_CONCURRENT}"
fi

# MaxArraySize caps the highest task index, not the number of tasks: past it
# sbatch says only "Invalid job array specification", however the range is cut
# without scontrol (a laptop, a dry run) there is no cap to read, and under
# pipefail a missing command would end the script without a word
CAP=$(scontrol show config 2>/dev/null | awk '/^MaxArraySize/ {print $3 - 1}' || true)
LAST=${ARRAY%%%*}
LAST=${LAST##*[-,]}
if [ -n "$CAP" ] && [ -n "$LAST" ] && [ -z "${LAST//[0-9]/}" ] && [ "$LAST" -gt "$CAP" ]; then
    echo "$PHASE: line $LAST is past $CAP, the highest array index this cluster" >&2
    echo "accepts (MaxArraySize). Split the file - campaign/README.md, step 4." >&2
    exit 1
fi

if [ -z "$TIME" ]; then
    TIME=$(python3 - "$PHASE" <<'PY' 2>/dev/null || true
import sys, pathlib
sys.path.insert(0, str(pathlib.Path('campaign').resolve()))
from cells.cost import TIME_LIMITS
seconds = TIME_LIMITS.get(sys.argv[1])
if seconds:
    print('%02d:%02d:00' % (int(seconds) // 3600, int(seconds) % 3600 // 60))
PY
)
fi

CMD=(sbatch --job-name="ds-${PHASE}" --array="$ARRAY")
[ -n "$TIME" ]      && CMD+=(--time="$TIME")
[ -n "$ACCOUNT" ]   && CMD+=(--account="$ACCOUNT")
[ -n "$PARTITION" ] && CMD+=(--partition="$PARTITION")
[ -n "$QOS" ]       && CMD+=(--qos="$QOS")
CMD+=("${PASS[@]+"${PASS[@]}"}" campaign/run.sbatch)

mkdir -p logs
if [ -z "$PARTITION" ] && [ -z "$ACCOUNT" ]; then
    echo "note       campaign/site.env names no partition and no account, so"
    echo "           neither flag is passed. That is correct on a cluster that"
    echo "           has defaults, and wrong on one that does not - check with"
    echo "           sinfo -s before submitting more than a slice." >&2
fi
echo "phase      $PHASE  ($TOTAL cells in $MANIFEST)"
echo "array      $ARRAY"
echo "results    $DEAPSLEEP_RESULTS"
echo "command    PHASE=$PHASE MANIFEST_DIR=$MANIFEST_DIR ${CMD[*]}"
if [ "$DRY" = 1 ]; then
    echo
    echo "(--dry-run: nothing submitted)"
    exit 0
fi
PHASE="$PHASE" MANIFEST_DIR="$MANIFEST_DIR" exec "${CMD[@]}"