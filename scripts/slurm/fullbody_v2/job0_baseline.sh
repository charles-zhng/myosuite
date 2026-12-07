#!/bin/bash
#SBATCH --job-name=fbv2_job0_baseline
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
# Job 0: baseline model-only scorecards of native (myo_sim:myofullbody) and v1
# (musclemimic_models). The CPU checks of both models run in the background while the
# GPU runs CPU-vs-Warp parity and the throughput curve; the two halves are then merged.
# Submit from the checkout to score: sbatch scripts/slurm/fullbody_v2/job0_baseline.sh
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=$MYOSUITE_ROOT/.venv
OUT=$MYOSUITE_FULLBODY_V2_OUT/scorecards/job0_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
cd "$REPO"
source "$VENV/bin/activate"
export PYTHONPATH="$REPO"
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$MYOSUITE_FULLBODY_V2_OUT/warp_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git log -1 --format='myosuite %H %s'
python -c "import myosuite; print('myosuite from', myosuite.__file__)"
CLI="python -u scripts/verify_fullbody_biomech.py"

for m in native v1; do
    $CLI --model $m --checks static,functional,energy,integrators,wraps,opensim \
        --out "$OUT/${m}_cpu.json" > "$OUT/${m}_cpu.log" 2>&1 &
done

rc=0
for m in native v1; do
    echo "=== warp $m ==="
    $CLI --model $m --checks warp --device cuda --out "$OUT/${m}_gpu.json" || rc=1
done
echo "=== pytest (suite self-tests) ==="
python -m pytest -p no:cacheprovider -q -rfEs myosuite/tests/test_fullbody_v2_ci_parity.py \
    myosuite/tests/test_fullbody_v2_warp_parity.py || rc=1

wait
for m in native v1; do
    echo "=== cpu $m ==="
    cat "$OUT/${m}_cpu.log"
    $CLI --merge "$OUT/${m}_cpu.json" "$OUT/${m}_gpu.json" --out "$OUT/${m}.json" || rc=1
done
echo "scorecards in $OUT"
echo "EXIT rc=$rc"
