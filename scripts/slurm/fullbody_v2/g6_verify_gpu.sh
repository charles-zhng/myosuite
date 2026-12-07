#!/bin/bash
#SBATCH --job-name=fbv2_g6_verify_gpu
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
# Full GPU verification of the myofullbody_v2 work, slow tests included: the Warp
# modules, the task / closed-loop / Warp-parity modules, the mjlab twins, and the
# mjlab-marked tests of the CPU job's files, as three pytest streams sharing the GPU.
# One output file per stream under $OUT. Submit from the repo (or worktree) root.
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${VENV:-$MYOSUITE_ROOT/.venv}
OUT=${OUT:-$MYOSUITE_FULLBODY_V2_OUT/logs/g6_verify_gpu_${SLURM_JOB_ID:-local}}
TMP=$MYOSUITE_FULLBODY_V2_OUT/pytest_tmp/g6_gpu_${SLURM_JOB_ID:-local}
cd "$REPO"
source "$VENV/bin/activate"
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export MYOSUITE_BIOMECH_REFS=${MYOSUITE_BIOMECH_REFS:-$MYOSUITE_BIOMECH_REFS}
export WARP_CACHE_PATH=$MYOSUITE_FULLBODY_V2_OUT/warp_cache
mkdir -p "$OUT" "$TMP"
nvidia-smi --query-gpu=name,driver_version --format=csv
git log -1 --format='myosuite %H %s' | tee "$OUT/commit.txt"
T=myosuite/tests
CPU_FILES="$(ls $T/test_fullbody_v2_*.py | grep -v -e '_warp.py$' -e warp_parity -e _task.py -e closed_loop.py | tr '\n' ' ')
    $T/test_elastic_muscle_cpu.py $T/test_metabolics.py $T/test_cmaes_calibration.py
    $T/test_joint_loads.py $T/test_subject_calibration.py $T/test_cocontraction.py
    $(ls $T/test_mimic_*.py | grep -v test_mimic_cpu_mjlab_twin.py | tr '\n' ' ')
    $T/test_model_builder.py $T/test_terms_cpu.py $T/test_fragment_compat.py $T/test_parity.py $T/test_registry.py
    $T/test_no_cluster_paths.py $T/test_term_catalog.py $T/test_import_footprint.py $T/test_mjlab_warning_filters.py"
declare -A SETS=(
    [warp_modules]="$(ls $T/test_fullbody_v2_*_warp.py | tr '\n' ' ') $T/test_cmaes_calibration_warp.py $T/test_elastic_muscle_warp.py"
    [task_twins]="$T/test_fullbody_v2_warp_parity.py $T/test_fullbody_v2_task.py $T/test_fullbody_v2_closed_loop.py $T/test_mjlab_cpu_twins.py $T/test_mimic_cpu_mjlab_twin.py $T/test_mjlab_mimic_reset_termination.py"
    [mjlab_marked_of_cpu_files]="$CPU_FILES"
)
declare -A MARK=(
    [warp_modules]="slow or not slow"
    [task_twins]="slow or not slow"
    [mjlab_marked_of_cpu_files]="mjlab"
)
declare -A PID
for g in "${!SETS[@]}"; do
    python -m pytest -p no:cacheprovider -m "${MARK[$g]}" -rfEs --durations=15 \
        --basetemp="$TMP/$g" ${SETS[$g]} > "$OUT/$g.txt" 2>&1 &
    PID[$g]=$!
done
rc=0
: > "$OUT/summary.txt"
for g in "${!SETS[@]}"; do
    wait "${PID[$g]}"; s=$?
    [ $s -eq 0 ] || rc=1
    printf '%-28s exit %s  %s\n' "$g" "$s" \
        "$(grep -E '^=* ?[0-9]+ (passed|failed|error|errors|skipped|deselected)' "$OUT/$g.txt" | tail -1)" \
        >> "$OUT/summary.txt"
done
cat "$OUT/summary.txt"
echo "EXIT rc=$rc outputs in $OUT"
