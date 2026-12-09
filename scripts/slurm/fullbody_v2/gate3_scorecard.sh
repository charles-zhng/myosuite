#!/bin/bash
#SBATCH --job-name=fbv2_gate3_scorecard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
# Full scorecard of native and the default v2: every CPU check (in the background)
# and the Warp parity/throughput checks, merged per model.
# Submit from the repo (or worktree) root: scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/gate3_scorecard.sh
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
OUT=${OUT:-$BASE/scorecards/gate3_${SLURM_JOB_ID:-local}}
MODELS=${MODELS:-native v2}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv
git log -1 --format='myosuite %H %s'
python -c "import myosuite, mujoco; print(myosuite.__file__, 'mujoco', mujoco.__version__)"

declare -A cpu_pid
for m in $MODELS; do
    python -u scripts/verify_fullbody_biomech.py --model "$m" \
        --checks static,functional,energy,integrators,wraps,opensim \
        --out "$OUT/${m}_cpu.json" > "$OUT/${m}_cpu.log" 2>&1 &
    cpu_pid[$m]=$!
done
rc=0
for m in $MODELS; do
    echo "=== $m warp ==="
    python -u scripts/verify_fullbody_biomech.py --model "$m" --checks warp --device cuda \
        --out "$OUT/${m}_gpu.json" || rc=1
done
for m in $MODELS; do
    wait "${cpu_pid[$m]}" || rc=1
    echo "=== $m cpu ==="
    grep -v "^$" "$OUT/${m}_cpu.log" | tail -30
    python scripts/verify_fullbody_biomech.py --merge "$OUT/${m}_cpu.json" "$OUT/${m}_gpu.json" \
        --out "$OUT/${m}.json" || rc=1
done
echo "EXIT rc=$rc scorecards in $OUT"
