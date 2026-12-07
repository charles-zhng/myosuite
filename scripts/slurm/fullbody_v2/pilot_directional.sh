#!/bin/bash
#SBATCH --job-name=fbv2_dir_pilot
#SBATCH --output=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.out
#SBATCH --error=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.err
#SBATCH --account=GPU_ACCOUNT
#SBATCH --partition=GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
# Pilot PPO of myoFullBodyDirectionalV2-v0 on one body (same reward and budget per body).
# Submit from the repo (or worktree) root, one job per body:
#   sbatch scripts/slurm/fullbody_v2/pilot_directional.sh MODEL [MINUTES] [NUM_ENVS]
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
source $MYOSUITE_ROOT/.venv/bin/activate
export PYTHONPATH=$REPO MUJOCO_GL=egl
export WARP_CACHE_PATH=$MYOSUITE_FULLBODY_V2_OUT/warp_cache
MODEL=${1:-myofullbody_v2}
MINUTES=${2:-25}
NUM_ENVS=${3:-4096}
OUT=$MYOSUITE_FULLBODY_V2_OUT/pilot_directional/${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git log -1 --format='myosuite %H %s'
python -c "import myosuite; print('myosuite at', myosuite.__file__)"
echo "=== $MODEL ($MINUTES min, $NUM_ENVS envs) ==="
python -u scripts/slurm/fullbody_v2/pilot_train.py --env-id myoFullBodyDirectionalV2-v0 \
    --model "$MODEL" --num-envs "$NUM_ENVS" --minutes "$MINUTES" --out "$OUT"
rc=$?
echo "EXIT rc=$rc out=$OUT"
