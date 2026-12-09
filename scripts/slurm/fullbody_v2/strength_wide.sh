#!/bin/bash
#SBATCH --job-name=fbv2_strength_wide
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# Evaluate bodies against measured joint moments (scripts/fullbody_v2/strength_wide.py),
# one process per body in parallel, then analyze. BODIES (space separated, default
# the five standard bodies), OUT (default $MYOSUITE_FULLBODY_V2_OUT/strength_wide/job_<id>),
# VARIANTS_JSON (optional variants file), MODE=evaluate|analyze|both (default both),
# EXTRA (extra analyze arguments).
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${MYOSUITE_ROOT:-$SLURM_SUBMIT_DIR}
VENV=${MYOSUITE_VENV:-$REPO/.venv}
: "${MYOSUITE_BIOMECH_REFS:?set MYOSUITE_BIOMECH_REFS}"
OUT=${OUT:-$BASE/strength_wide/job_${SLURM_JOB_ID}}
MODE=${MODE:-both}
BODIES=${BODIES:-original v2 v2_ref_male_rigid v2_elastic v2_elastic_ref_male_elastic}
mkdir -p "$OUT"
cd "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=$VENV/bin/python
SCRIPT=$REPO/scripts/fullbody_v2/strength_wide.py
git -C "$REPO" log -1 --format='myosuite %H %s'
VJ=()
[[ -n ${VARIANTS_JSON:-} ]] && VJ=(--variants-json "$VARIANTS_JSON")
rc=0
if [[ $MODE == evaluate || $MODE == both ]]; then
    pids=()
    for b in $BODIES; do
        $PY -I -u "$SCRIPT" evaluate --body "$b" "${VJ[@]}" --out "$OUT" >"$OUT/eval_${b//:/_}.log" 2>&1 &
        pids+=($!)
        sleep 20
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    tail -n 3 "$OUT"/eval_*.log
fi
if [[ $MODE == analyze || $MODE == both ]]; then
    $PY -I -u "$SCRIPT" analyze --dir "$OUT" --bodies $BODIES ${EXTRA:-} || rc=1
fi
echo "STRENGTH_WIDE_DONE rc=$rc out=$OUT"
exit $rc
