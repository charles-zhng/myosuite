#!/bin/bash
#SBATCH --job-name=fbv2_g8_hands_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# P2.9 hands on CPU: the hand scenarios and grip/pinch strength
# (scripts/fullbody_v2/hand_scenarios.py), the muscle-parameter table regenerated
# on the new finger ranges (into $OUT/regen, for review before it is committed), and
# the CPU tests of the hand pass and of the modules it touches. Submit with submit.sh from the
# repo (or worktree) root; STAGES selects "scenarios regen tests".
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
OUT=${OUT:-$BASE/g8_hands/cpu_${SLURM_JOB_ID:-local}}
TMP=$BASE/pytest_tmp/g8_hands_cpu_${SLURM_JOB_ID:-local}
REFS=${MYOSUITE_BIOMECH_REFS:?see scripts/slurm/fullbody_v2/README.md}
STAGES=${STAGES:-"scenarios regen tests"}
TESTS=${TESTS:-"myosuite/tests/test_fullbody_v2_p2_fingers.py myosuite/tests/test_fullbody_v2_builder.py myosuite/tests/test_fullbody_v2_p0_symmetry.py"}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
mkdir -p "$OUT" "$TMP"
git log -1 --format='myosuite %H %s' | tee "$OUT/commit.txt"
git status --short > "$OUT/status.txt"
pids=()
if [[ $STAGES == *scenarios* ]]; then
    python scripts/fullbody_v2/hand_scenarios.py --out "$OUT/hand_scenarios.json" \
        --procs 8 > "$OUT/scenarios.txt" 2>&1 &
    pids+=($!)
fi
if [[ $STAGES == *regen* ]]; then
    mkdir -p "$OUT/regen"
    python -c "
import sys
from pathlib import Path
from myosuite.core.fullbody_v2 import muscle_params as mp
print(mp.regenerate_tables(Path(sys.argv[1]), Path(sys.argv[2])))
" "$REFS" "$OUT/regen" > "$OUT/regen.txt" 2>&1 &
    pids+=($!)
fi
if [[ $STAGES == *tests* ]]; then
    python -m pytest -p no:cacheprovider -m "slow or not slow" -rfEs -s --durations=15 \
        --basetemp="$TMP/t" $TESTS > "$OUT/tests.txt" 2>&1 &
    pids+=($!)
fi
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
grep -E '^=* ?[0-9]+ (passed|failed|error|errors|skipped)' "$OUT/tests.txt" 2>/dev/null | tail -1
echo "EXIT rc=$rc outputs in $OUT"
