#!/bin/bash
#SBATCH --job-name=fbv2_strength_wide_fit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
# Fit the wide strength variants (scripts/fullbody_v2/strength_wide_fit.py): the
# rigid and elastic fits in parallel, the elastic speed grids (one process per
# group), then a candidate variants file $OUT/strength_variants.json. STAGES
# (default "fit velocity write"), TENDONS (default "rigid elastic"), TOGGLES
# (JSON of extra builder toggles), OUT (default
# $MYOSUITE_FULLBODY_V2_OUT/strength_wide_fit/job_<id>), EXTRA (fit arguments).
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${MYOSUITE_ROOT:-$SLURM_SUBMIT_DIR}
VENV=${MYOSUITE_VENV:-$REPO/.venv}
: "${MYOSUITE_BIOMECH_REFS:?set MYOSUITE_BIOMECH_REFS}"
OUT=${OUT:-$BASE/strength_wide_fit/job_${SLURM_JOB_ID}}
STAGES=${STAGES:-fit velocity write}
mkdir -p "$OUT"
cd "$OUT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=$VENV/bin/python
SCRIPT=$REPO/scripts/fullbody_v2/strength_wide_fit.py
git -C "$REPO" log -1 --format='myosuite %H %s'
rc=0
if [[ $STAGES == *fit* ]]; then
    pids=()
    for t in ${TENDONS:-rigid elastic}; do
        $PY -I -u "$SCRIPT" fit --base "ref_male_$t" --name "ref_male_wide_$t" --out "$OUT" ${TOGGLES:+--body-toggles "$TOGGLES"} ${EXTRA:-} >"$OUT/fit_$t.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    tail -n 5 "$OUT"/fit_*.log
fi
if [[ $STAGES == *check* ]]; then
    for f in "$OUT"/fit_ref_male_wide_*.json; do
        $PY -I -u "$SCRIPT" check --fit-json "$f" || rc=1
    done
fi
if [[ $STAGES == *velocity* && -f $OUT/fit_ref_male_wide_elastic.json ]]; then
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    pids=()
    for a in ankle_plantarflexion ankle_dorsiflexion knee_extension knee_flexion hip_extension hip_flexion; do
        $PY -I -u "$SCRIPT" velocity --fit-json "$OUT/fit_ref_male_wide_elastic.json" --action "$a" --out "$OUT" >"$OUT/velocity_$a.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    tail -n 2 "$OUT"/velocity_*.log
fi
if [[ $STAGES == *write* ]]; then
    $PY -I -u "$SCRIPT" write --fit-json "$OUT"/fit_ref_male_wide_*.json --variants-json "$OUT/strength_variants.json" || rc=1
fi
echo "STRENGTH_WIDE_FIT_DONE rc=$rc out=$OUT"
exit $rc
