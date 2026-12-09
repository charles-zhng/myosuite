#!/bin/bash
#SBATCH --job-name=fbv2_g6_eval_pilot
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# Pipeline check of scripts/eval_fullbody_v2_biomech.py on the Job 66864911 pilot
# checkpoints (35 min of PPO, policies that still fall), CPU and mjlab, plus an
# elastic-muscle smoke of the build order. Submit with submit.sh from the repo (or worktree) root.
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
PILOT=${PILOT:-$BASE/pilot/66864911}
CLIPS=${MYOSUITE_BIOMECH_REFS:?see scripts/slurm/fullbody_v2/README.md}/clips/camargo2021
OUT=${OUT:-$BASE/eval/g6_${SLURM_JOB_ID:-local}}
SECONDS_EVAL=${SECONDS_EVAL:-10}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv
git log -1 --format='myosuite %H %s'
python -c "import myosuite; print(myosuite.__file__)"

rc=0
run() {
    local name=$1; shift
    echo "=== $name ==="
    python -u scripts/eval_fullbody_v2_biomech.py --backend both --seconds "$SECONDS_EVAL" \
        --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
    local s=$?
    echo "exit $s"; tail -25 "$OUT/$name.log"
    [ $s -eq 0 ] || rc=1
}
V2_CKPT=$(ls -v "$PILOT"/myofullbody_v2/rsl_rl/model_*.pt | tail -1)
NAT_CKPT=$(ls -v "$PILOT"/myofullbody_v2_native/rsl_rl/model_*.pt | tail -1)
run v2core_as_trained --policy "$V2_CKPT" --model myofullbody_v2 \
    --body-json '{"enable_muscle_params": false}' \
    --clip "$CLIPS/myofullbody_v2/AB06_treadmill_speed125.npz"
run v2core_current_default --policy "$V2_CKPT" --model myofullbody_v2 \
    --clip "$CLIPS/myofullbody_v2/AB06_treadmill_speed125.npz"
run native --policy "$NAT_CKPT" --model myofullbody_v2_native \
    --clip "$CLIPS/myofullbody_v2_native/AB06_treadmill_speed125.npz"
SECONDS_EVAL=0.5 run elastic_zero_smoke --baseline zero --model myofullbody_v2 \
    --body-json '{"enable_elastic_muscles": true}' \
    --clip "$CLIPS/myofullbody_v2/AB06_treadmill_speed125.npz"
echo "EXIT rc=$rc outputs in $OUT"
