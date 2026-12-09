#!/bin/bash
#SBATCH --job-name=w5_scap_gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
# P3.14 scapula_glide on MuJoCo Warp: stability at 1024 worlds (3 integrators, passive drop and
# random excitation), CPU/Warp parity and throughput; then the Warp pytest module.
# SCRIPT: scorecard script (w5b_gpu.py); submit with submit.sh from the worktree root.
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
OUT=${OUT:-$BASE/scorecards/w5_p3/scapula/gpu_${SLURM_JOB_ID:-local}}
SCRIPT=${SCRIPT:?path to the scorecard script}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv
git log -1 --format='myosuite %H %s'
python -c "import myosuite, mujoco; print(myosuite.__file__, 'mujoco', mujoco.__version__)"
rc=0
python -u "$SCRIPT" "$OUT/scorecard.json" "${NWORLD:-1024}" "${DUR:-5.0}" ${VARIANTS:-} || rc=1
if [ -n "${PYTEST:-}" ]; then
    mkdir -p "$BASE/pytest_tmp/w5b"
    python -m pytest -p no:cacheprovider $PYTEST -q -rfEs \
        --basetemp="$BASE/pytest_tmp/w5b/gpu_${SLURM_JOB_ID:-local}" \
        > "$OUT/pytest.log" 2>&1 || rc=1
    tail -15 "$OUT/pytest.log"
fi
echo "EXIT rc=$rc results in $OUT"
