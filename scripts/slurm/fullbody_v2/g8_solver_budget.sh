#!/bin/bash
#SBATCH --job-name=fbv2_g8_solver_budget
#SBATCH --output=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.out
#SBATCH --error=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.err
#SBATCH --account=GPU_ACCOUNT
#SBATCH --partition=GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# Throughput and Warp solver-limit statistics of the v2 Newton budgets, raw
# mujoco_warp and the mjlab twin (scripts/slurm/fullbody_v2/g8_solver_budget.py).
# Submit from the repo (or worktree) root.
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${VENV:-$MYOSUITE_ROOT/.venv}
OUT=${OUT:-$MYOSUITE_FULLBODY_V2_OUT/g8/solver_budget_${SLURM_JOB_ID:-local}.jsonl}
cd "$REPO"
source "$VENV/bin/activate"
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$MYOSUITE_FULLBODY_V2_OUT/warp_cache
nvidia-smi --query-gpu=name,driver_version --format=csv
python -u scripts/slurm/fullbody_v2/g8_solver_budget.py --out "$OUT" "$@"
echo "EXIT outputs in $OUT"
