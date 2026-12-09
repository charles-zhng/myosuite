#!/bin/bash
#SBATCH --job-name=fbv2_gate3
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# Gate 3: solver sweep of myofullbody_v2 with the passive_params pass on
# (scripts/fullbody_v2/solver_sweep.py, stage STAGE: gate3pilot or gate3).
# Only non-finite or |qvel| >= 1e3 worlds fail; limit excursions are reported.
# Resumes from its .jsonl, so a resubmission continues where a run stopped.
# Submit from the checkout:
#   STAGE=gate3 scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/gate3_passive_sweep.sh
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
SWEEP=$BASE/sweeps/gate3_passive
STAGE=${STAGE:-gate3}
BUDGET_MIN=${BUDGET_MIN:-50}
mkdir -p "$SWEEP"
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH="$REPO"
export WARP_CACHE_PATH=$BASE/warp_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git log -1 --format='myosuite %H %s'
git status --short
python -c "import myosuite; print('myosuite from', myosuite.__file__)"
python -u scripts/fullbody_v2/solver_sweep.py --stage "$STAGE" --out "$SWEEP" \
    --budget-min "$BUDGET_MIN" --no-limit-fail ${SWEEP_ARGS:-}
rc=$?
echo "EXIT rc=$rc"
exit $rc
