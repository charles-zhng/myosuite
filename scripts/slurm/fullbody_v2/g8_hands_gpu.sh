#!/bin/bash
#SBATCH --job-name=fbv2_g8_hands_gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
# P2.9 hands on one H100: the Warp tests of the hand pass, then the per-body-part
# throughput table (scripts/fullbody_v2/body_part_throughput.py, $REPEATS repeats,
# each point in a fresh process). STAGES selects "tests throughput". Submit with submit.sh from the
# repo (or worktree) root.
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
OUT=${OUT:-$BASE/g8_hands/gpu_${SLURM_JOB_ID:-local}}
TMP=$BASE/pytest_tmp/g8_hands_gpu_${SLURM_JOB_ID:-local}
STAGES=${STAGES:-"tests throughput"}
REPEATS=${REPEATS:-3}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
mkdir -p "$OUT" "$TMP"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$OUT/gpu.txt"
git log -1 --format='myosuite %H %s' | tee "$OUT/commit.txt"
git status --short > "$OUT/status.txt"
rc=0
if [[ $STAGES == *tests* ]]; then
    python -m pytest -p no:cacheprovider -m "slow or not slow" -rfEs -s --durations=15 \
        --basetemp="$TMP/t" myosuite/tests/test_fullbody_v2_p2_fingers_warp.py \
        > "$OUT/tests.txt" 2>&1 || rc=1
    grep -E '^=* ?[0-9]+ (passed|failed|error|errors|skipped)' "$OUT/tests.txt" | tail -1
fi
if [[ $STAGES == *throughput* ]]; then
    python scripts/fullbody_v2/body_part_throughput.py all --out "$OUT/throughput" \
        --repeats "$REPEATS" > "$OUT/throughput.txt" 2>&1 || rc=1
    python scripts/fullbody_v2/body_part_throughput.py table --out "$OUT/throughput"
fi
echo "EXIT rc=$rc outputs in $OUT"
