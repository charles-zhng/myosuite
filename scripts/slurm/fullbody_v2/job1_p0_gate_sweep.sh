#!/bin/bash
#SBATCH --job-name=fbv2_job1
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
# Job 1: P0 gate of myofullbody_v2 and the GPU solver sweep (scripts/fullbody_v2/solver_sweep.py).
# MODE=pilot: a few sweep points for timing. MODE=main (default): the P0 gate scorecards (CPU
# checks in the background, Warp parity on the GPU) for the pre-Job-1 build and the current
# default, the CPU confirmation runs in the background, then sweep stage STAGE (default v2c,
# with the contacts pass). MODE=sweep: only
# sweep stage STAGE. SWEEP_ARGS is passed to the sweep (e.g. "--blocks A"). Sweeps resume
# from their .jsonl, so a resubmission continues where a previous run stopped.
# Submit from the checkout:
#   SWEEP_ARGS="--blocks P --no-limit-fail" MODE=main scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/job1_p0_gate_sweep.sh
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
SWEEP=$BASE/sweeps/job1
CARDS=$BASE/scorecards/job1_${SLURM_JOB_ID:-local}
MODE=${MODE:-main}
STAGE=${STAGE:-v2c}
BUDGET_MIN=${BUDGET_MIN:-55}
mkdir -p "$SWEEP" "$CARDS"
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH="$REPO"
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git log -1 --format='myosuite %H %s'
python -c "import myosuite; print('myosuite from', myosuite.__file__)"
SWEEP_CLI="python -u scripts/fullbody_v2/solver_sweep.py"
CLI="python -u scripts/verify_fullbody_biomech.py"
PRE="scripts.fullbody_v2.solver_sweep:pre_job1_spec"
rc=0

if [ "$MODE" = pilot ]; then
    $SWEEP_CLI --stage pilot --out "$SWEEP" || rc=1
    echo "EXIT rc=$rc"
    exit $rc
fi
if [ "$MODE" = sweep ]; then
    $SWEEP_CLI --stage "$STAGE" --out "$SWEEP" --budget-min "$BUDGET_MIN" ${SWEEP_ARGS:-} || rc=1
    echo "EXIT rc=$rc"
    exit $rc
fi

# CPU halves of the P0 gate and the CPU confirmation runs, in the background.
$CLI --model v2 --checks static,functional,energy,integrators,wraps,opensim \
    --solver-iters 4:8:1,8:12:0,100:50:0 --out "$CARDS/v2_cpu.json" > "$CARDS/v2_cpu.log" 2>&1 &
$CLI --model "$PRE" --checks integrators --solver-iters 4:8:1,8:12:0,100:50:0 \
    --out "$CARDS/v2pre_cpu.json" > "$CARDS/v2pre_cpu.log" 2>&1 &
$SWEEP_CLI --stage cpu --out "$SWEEP" --procs 5 --seeds 8 > "$SWEEP/cpu.log" 2>&1 &

for m in v2 "$PRE"; do
    tag=$([ "$m" = v2 ] && echo v2 || echo v2pre)
    echo "=== warp $tag ==="
    $CLI --model "$m" --checks warp --device cuda --num-envs 1024,4096 --out "$CARDS/${tag}_gpu.json" || rc=1
done

echo "=== sweep $STAGE ${SWEEP_ARGS:-} ==="
$SWEEP_CLI --stage "$STAGE" --out "$SWEEP" --budget-min "$BUDGET_MIN" ${SWEEP_ARGS:-} || rc=1

wait
cat "$CARDS/v2_cpu.log" "$CARDS/v2pre_cpu.log"
tail -40 "$SWEEP/cpu.log"
$CLI --merge "$CARDS/v2_cpu.json" "$CARDS/v2_gpu.json" --out "$CARDS/v2.json" || rc=1
$CLI --merge "$CARDS/v2pre_cpu.json" "$CARDS/v2pre_gpu.json" --out "$CARDS/v2pre.json" || rc=1
echo "scorecards in $CARDS, sweep in $SWEEP"
echo "EXIT rc=$rc"
