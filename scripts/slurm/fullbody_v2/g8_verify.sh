#!/bin/bash
#SBATCH --job-name=fbv2_g8_verify
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# Verification of myoFullBodyDirectionalV2-v0 and of the tracking code it shares, as
# parallel pytest groups (one output file per group under $OUT). MARK selects the
# tests: "not mjlab" on a CPU node, "mjlab" (slow included) on a GPU node. Resources
# come from the submit.sh command line (--gres=gpu selects the GPU account), e.g.
#   MARK='not mjlab' scripts/slurm/fullbody_v2/submit.sh --cpus-per-task=16 \
#       scripts/slurm/fullbody_v2/g8_verify.sh
#   MARK=mjlab scripts/slurm/fullbody_v2/submit.sh --gres=gpu:1 --cpus-per-task=8 \
#       scripts/slurm/fullbody_v2/g8_verify.sh
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
MARK=${MARK:-not mjlab}
TAG=$([ "$MARK" = "mjlab" ] && echo gpu || echo cpu)
OUT=${OUT:-$BASE/logs/g8_verify_${TAG}_${SLURM_JOB_ID:-local}}
TMP=$BASE/pytest_tmp/g8_${TAG}_${SLURM_JOB_ID:-local}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO MUJOCO_GL=egl OMP_NUM_THREADS=2
export WARP_CACHE_PATH=$BASE/warp_cache
mkdir -p "$OUT" "$TMP"
nvidia-smi --query-gpu=name,driver_version --format=csv 2>/dev/null
git log -1 --format='myosuite %H %s' | tee "$OUT/commit.txt"
T=myosuite/tests
declare -A SETS=(
    [directional]="$T/test_fullbody_v2_directional.py"
    [tracking]="$T/test_fullbody_v2_task.py $T/test_mimic_track.py $T/test_mimic_cpu_mjlab_twin.py $T/test_mjlab_mimic_reset_termination.py $T/test_cocontraction.py"
    [mimic]="$(ls $T/test_mimic_*.py | grep -v -e test_mimic_track.py -e test_mimic_cpu_mjlab_twin.py | tr '\n' ' ')"
    [twins]="$T/test_mjlab_cpu_twins.py $T/test_mjlab_warning_filters.py $T/test_train_mjlab.py"
    [registry_contracts]="$T/test_registry.py $T/test_obs_contract.py $T/test_reset_reproducibility.py $T/test_runtime_geometry_consistency.py $T/test_term_catalog.py $T/test_import_footprint.py"
    [agents_block]="$T/test_model_builder.py $T/test_terms_cpu.py $T/test_fragment_compat.py $T/test_parity.py"
)
declare -A PID
for g in "${!SETS[@]}"; do
    python -m pytest -p no:cacheprovider -m "$MARK" -rfEs --durations=15 \
        --basetemp="$TMP/$g" ${SETS[$g]} > "$OUT/$g.txt" 2>&1 &
    PID[$g]=$!
done
rc=0
: > "$OUT/summary.txt"
for g in "${!SETS[@]}"; do
    wait "${PID[$g]}"; s=$?
    [ $s -eq 0 ] || [ $s -eq 5 ] || rc=1  # 5: no test selected by MARK
    printf '%-20s exit %s  %s\n' "$g" "$s" \
        "$(grep -E '^=* ?[0-9]+ (passed|failed|error|errors|skipped|deselected)' "$OUT/$g.txt" | tail -1)" \
        >> "$OUT/summary.txt"
done
cat "$OUT/summary.txt"
echo "EXIT rc=$rc outputs in $OUT"
