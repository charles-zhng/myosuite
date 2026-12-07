#!/bin/bash
#SBATCH --job-name=fbv2_pilot
#SBATCH --output=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.out
#SBATCH --error=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.err
#SBATCH --account=GPU_ACCOUNT
#SBATCH --partition=GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:55:00
# Pilot PPO of myoMimicFullbodyV2-v0: v2 core then native, same clip, reward and budget.
# Submit from the repo (or worktree) root:
#   sbatch scripts/slurm/fullbody_v2/pilot_v2.sh [MINUTES] [NUM_ENVS]
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
source $MYOSUITE_ROOT/.venv/bin/activate
export PYTHONPATH=$REPO MUJOCO_GL=egl
export WARP_CACHE_PATH=$MYOSUITE_FULLBODY_V2_OUT/warp_cache
MINUTES=${1:-35}
NUM_ENVS=${2:-4096}
CLIPS=$MYOSUITE_BIOMECH_REFS/clips/camargo2021
# clip folder per model: the one fitted to the body's current kinematic fingerprint
declare -A CLIP_DIR=([myofullbody_v2]=myofullbody_v2-5c12d6cdd05920de [myofullbody_v2_native]=myofullbody_v2_native)
OUT=$MYOSUITE_FULLBODY_V2_OUT/pilot/${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git log -1 --format='myosuite %H %s'
python -c "import myosuite; print('myosuite at', myosuite.__file__)"
rc=0
for MODEL in myofullbody_v2 myofullbody_v2_native; do
    echo "=== $MODEL ($MINUTES min, $NUM_ENVS envs) ==="
    python -u scripts/slurm/fullbody_v2/pilot_train.py --model "$MODEL" \
        --clip "$CLIPS/${CLIP_DIR[$MODEL]}/AB06_treadmill_speed125.npz" \
        --num-envs "$NUM_ENVS" --minutes "$MINUTES" --out "$OUT" || rc=1
done
echo "EXIT rc=$rc out=$OUT"
