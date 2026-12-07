#!/bin/bash
#SBATCH --job-name=fbv2_gate3_calib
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
# P1.7 strength calibration evidence: tests (CPU + GPU), OpenSim-target, recovery,
# human-data and normative calibrations, and evaluator throughput.
# Submit from the repo (or worktree) root: sbatch scripts/slurm/fullbody_v2/gate3_calibration.sh
set -uo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
VENV=${VENV:-$MYOSUITE_ROOT/.venv}
OUT=$MYOSUITE_FULLBODY_V2_OUT/calibration/job_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd "$REPO"
export PYTHONPATH=$REPO
export WARP_CACHE_PATH=$MYOSUITE_FULLBODY_V2_OUT/warp_cache
PY=$VENV/bin/python
nvidia-smi --query-gpu=name,driver_version --format=csv
git log -1 --format='myosuite %H %s'
$PY -c "import myosuite, mujoco, mujoco_warp, torch; print(myosuite.__file__, mujoco.__version__, torch.__version__)"

echo "=== pytest ==="
$PY -m pytest -p no:cacheprovider myosuite/tests/test_cmaes_calibration.py \
    myosuite/tests/test_cmaes_calibration_warp.py -q -rfEs --durations=10 \
    --basetemp=$MYOSUITE_FULLBODY_V2_OUT/pytest_tmp/gate3_${SLURM_JOB_ID}
tests=$?

CAL="$PY -u scripts/fullbody_v2/calibrate_strength.py --device cuda --dtype float32"
rc=0
run() { echo "=== $1 ==="; shift; /usr/bin/time -f "wall %e s" $CAL "$@" || rc=1; }

run "opensim fmg (+ benchmark)" --target opensim --popsize 64 --max-evals 60000 --benchmark --out "$OUT/opensim_fmg.json"
run "opensim per-muscle" --target opensim --grouping muscle --popsize 128 --max-evals 400000 --out "$OUT/opensim_muscle.json"
run "opensim fmg, force only" --target opensim --no-length --popsize 64 --max-evals 30000 --out "$OUT/opensim_fmg_force.json"
for seed in 1 2 3; do
    run "recovery fmg seed $seed" --target opensim --stride 2 --synthetic $seed --popsize 64 --max-evals 60000 --out "$OUT/recovery_fmg_s$seed.json"
done
run "recovery per-muscle seed 1" --target opensim --stride 2 --grouping muscle --synthetic 1 --popsize 128 --max-evals 300000 --out "$OUT/recovery_muscle_s1.json"
run "elastic legs vs OpenSim model tendons" --target opensim --tendon-model model --elastic --stride 2 --popsize 64 --max-evals 30000 --out "$OUT/opensim_elastic_fmg.json"
run "biodex knee (DM, 172 cm)" --target biodex --grouping knee --no-length --height-scale 1.0118 --force-min 0.02 --popsize 32 --max-evals 5000 --out "$OUT/biodex_knee.json"
run "anderson 18-25 M" --target anderson --age-group 18-25 --sex M --popsize 64 --max-evals 60000 --out "$OUT/anderson_young_m.json"
run "anderson >65 M" --target anderson --age-group ">65" --sex M --popsize 64 --max-evals 60000 --out "$OUT/anderson_old_m.json"
echo "EXIT tests=$tests runs=$rc out=$OUT"
