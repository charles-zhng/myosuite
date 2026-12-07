#!/bin/bash
#SBATCH --job-name=w5_scap_gpu
#SBATCH --output=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.out
#SBATCH --error=$MYOSUITE_FULLBODY_V2_OUT/logs/%x_%j.err
#SBATCH --account=GPU_ACCOUNT
#SBATCH --partition=GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
# P3.14 scapula_glide on MuJoCo Warp: stability at 1024 worlds (3 integrators, passive drop and
# random excitation), CPU/Warp parity and throughput; then the Warp pytest module.
# SCRIPT: scorecard script (w5b_gpu.py); submit from the worktree root.
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${VENV:-$MYOSUITE_ROOT/.venv}
OUT=${OUT:-$MYOSUITE_FULLBODY_V2_OUT/scorecards/w5_p3/scapula/gpu_${SLURM_JOB_ID:-local}}
SCRIPT=${SCRIPT:?path to the scorecard script}
cd "$REPO"
source "$VENV/bin/activate"
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$MYOSUITE_FULLBODY_V2_OUT/warp_cache
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv
git log -1 --format='myosuite %H %s'
python -c "import myosuite, mujoco; print(myosuite.__file__, 'mujoco', mujoco.__version__)"
rc=0
python -u "$SCRIPT" "$OUT/scorecard.json" "${NWORLD:-1024}" "${DUR:-5.0}" ${VARIANTS:-} || rc=1
if [ -n "${PYTEST:-}" ]; then
    mkdir -p $MYOSUITE_FULLBODY_V2_OUT/pytest_tmp/w5b
    python -m pytest -p no:cacheprovider $PYTEST -q -rfEs \
        --basetemp=$MYOSUITE_FULLBODY_V2_OUT/pytest_tmp/w5b/gpu_${SLURM_JOB_ID:-local} \
        > "$OUT/pytest.log" 2>&1 || rc=1
    tail -15 "$OUT/pytest.log"
fi
echo "EXIT rc=$rc results in $OUT"
