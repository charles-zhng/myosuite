#!/bin/bash
#SBATCH --job-name=fbv2_g8_solver_budget
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# Throughput and Warp solver-limit statistics of the v2 Newton budgets, raw
# mujoco_warp and the mjlab twin (scripts/slurm/fullbody_v2/g8_solver_budget.py).
# Submit with submit.sh from the repo (or worktree) root.
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
OUT=${OUT:-$BASE/g8/solver_budget_${SLURM_JOB_ID:-local}.jsonl}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
nvidia-smi --query-gpu=name,driver_version --format=csv
python -u scripts/slurm/fullbody_v2/g8_solver_budget.py --out "$OUT" "$@"
echo "EXIT outputs in $OUT"
