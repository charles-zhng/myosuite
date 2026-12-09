#!/bin/bash
#SBATCH --job-name=fbv2_dir_pilot
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
# Pilot PPO of myoFullBodyDirectionalV2-v0 on one body (same reward and budget per body).
# Submit from the repo (or worktree) root, one job per body:
#   scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/pilot_directional.sh MODEL [MINUTES] [NUM_ENVS]
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
MODEL=${1:-myofullbody_v2}
MINUTES=${2:-25}
NUM_ENVS=${3:-4096}
OUT=$BASE/pilot_directional/${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git log -1 --format='myosuite %H %s'
python -c "import myosuite; print('myosuite at', myosuite.__file__)"
echo "=== $MODEL ($MINUTES min, $NUM_ENVS envs) ==="
python -u scripts/slurm/fullbody_v2/pilot_train.py --env-id myoFullBodyDirectionalV2-v0 \
    --model "$MODEL" --num-envs "$NUM_ENVS" --minutes "$MINUTES" --out "$OUT"
rc=$?
echo "EXIT rc=$rc out=$OUT"
