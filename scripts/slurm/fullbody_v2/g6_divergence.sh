#!/bin/bash
#SBATCH --job-name=fbv2_g6_divergence
#SBATCH --output=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.out
#SBATCH --error=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.err
#SBATCH --account=GPU_ACCOUNT
#SBATCH --partition=GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# CPU vs mjlab and mjlab vs mjlab zero-excitation playback per body config and
# solver budget, with mjlab throughput (scripts/slurm/fullbody_v2/g6_divergence.py).
# Submit from the repo (or worktree) root.
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${VENV:-$MYOSUITE_ROOT/.venv}
OUT=${OUT:-$MYOSUITE_FULLBODY_V2_OUT/g6/div_gpu_${SLURM_JOB_ID:-local}.jsonl}
CONFIGS=${CONFIGS:-v2,native,v2-enable_muscle_params,v2-fix_couplings,v2@it30ls30,v2@it100ls100}
cd "$REPO"
source "$VENV/bin/activate"
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$MYOSUITE_FULLBODY_V2_OUT/warp_cache
nvidia-smi --query-gpu=name,driver_version --format=csv
git log -1 --format='myosuite %H %s'
python -u scripts/slurm/fullbody_v2/g6_divergence.py --mode gpu --configs "$CONFIGS" \
    --seconds 3 --throughput-envs 4096 --out "$OUT"
G6_TOLERANCE=1e-10 python -u scripts/slurm/fullbody_v2/g6_divergence.py --mode gpu \
    --configs v2@it100ls100 --seconds 3 --throughput-envs 4096 --out "$OUT"
echo "EXIT outputs in $OUT"
