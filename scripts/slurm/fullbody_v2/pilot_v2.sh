#!/bin/bash
#SBATCH --job-name=fbv2_pilot
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:55:00
# Pilot PPO of myoMimicFullbodyV2-v0: v2 core then native, same clip, reward and budget.
# Submit from the repo (or worktree) root:
#   scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/pilot_v2.sh [MINUTES] [NUM_ENVS]
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
MINUTES=${1:-35}
NUM_ENVS=${2:-4096}
CLIPS=${MYOSUITE_BIOMECH_REFS:?see scripts/slurm/fullbody_v2/README.md}/clips/camargo2021
# clip folder per model: the one fitted to the body's current kinematic fingerprint
declare -A CLIP_DIR=([myofullbody_v2]=myofullbody_v2-5c12d6cdd05920de [myofullbody_v2_native]=myofullbody_v2_native-ff0dd38ee55784a0)
OUT=$BASE/pilot/${SLURM_JOB_ID:-local}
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
