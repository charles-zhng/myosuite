#!/bin/bash
#SBATCH --job-name=fbv2_strength_variants
#SBATCH --output=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.out
#SBATCH --error=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.err
#SBATCH --account=GPU_ACCOUNT
#SBATCH --partition=GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
# Regenerate myosuite/core/fullbody_v2/data/strength_variants.json from the staged
# reference data, then validate the variants (passive change, CPU and 1024-world
# mjlab stability). MODE=fit|validate|both (default both); PERSONS / TENDONS
# restrict the validation (e.g. TENDONS=elastic) to split it over jobs.
# Submit from the repo (or worktree) root: sbatch scripts/slurm/fullbody_v2/strength_variants.sh
set -uo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
VENV=${VENV:-$MYOSUITE_ROOT/.venv}
MODE=${MODE:-both}
OUT=${OUT:-$MYOSUITE_FULLBODY_V2_OUT/calibration/g6_variants/job_${SLURM_JOB_ID}}
mkdir -p "$OUT"
cd "$REPO"
export PYTHONPATH=$REPO
export MYOSUITE_SCRATCH=$OUT/tmp
export WARP_CACHE_PATH=$MYOSUITE_FULLBODY_V2_OUT/warp_cache
PY=$VENV/bin/python
nvidia-smi --query-gpu=name,driver_version --format=csv
git log -1 --format='myosuite %H %s'
$PY -c "import myosuite, mujoco, mujoco_warp, torch; print(myosuite.__file__, mujoco.__version__, torch.__version__)"
rc=0
if [[ $MODE == fit || $MODE == both ]]; then
    /usr/bin/time -f "fit wall %e s" $PY -u scripts/fullbody_v2/make_strength_variants.py \
        --device cuda --max-evals 60000 --popsize 64 --check --out-dir "$OUT" || rc=1
fi
if [[ $MODE == validate || $MODE == both ]]; then
    /usr/bin/time -f "validate wall %e s" $PY -u scripts/fullbody_v2/make_strength_variants.py \
        --validate --device cuda --nworld 1024 --out-dir "$OUT" \
        --persons ${PERSONS:-ref_male AB06 AB07} --tendons ${TENDONS:-rigid elastic} || rc=1
fi
echo "EXIT rc=$rc out=$OUT"
exit $rc
