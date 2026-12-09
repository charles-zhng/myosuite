#!/bin/bash
#SBATCH --job-name=fbv2_g6_verify_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
# Full CPU verification of the myofullbody_v2 work, slow tests included: every
# non-Warp test_fullbody_v2_* module (the task / closed-loop / Warp-parity modules
# run in the GPU job), the biomechanics modules, the mimic tests and the AGENTS.md
# block, as parallel pytest groups with "-m 'not mjlab'" (the GPU job runs the
# mjlab-marked tests of the same files). One output file per group under $OUT.
# Submit with submit.sh from the repo (or worktree) root.
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
OUT=${OUT:-$BASE/logs/g6_verify_cpu_${SLURM_JOB_ID:-local}}
TMP=$BASE/pytest_tmp/g6_cpu_${SLURM_JOB_ID:-local}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO
export MUJOCO_GL=egl
export MYOSUITE_BIOMECH_REFS=${MYOSUITE_BIOMECH_REFS:?see scripts/slurm/fullbody_v2/README.md}
export OMP_NUM_THREADS=2
mkdir -p "$OUT" "$TMP"
git log -1 --format='myosuite %H %s' | tee "$OUT/commit.txt"
python -c "import myosuite, mujoco; print(myosuite.__file__, 'mujoco', mujoco.__version__)"
T=myosuite/tests
declare -A SETS=(
    [wrapping]="$T/test_fullbody_v2_p1_wrapping.py"
    [elastic]="$T/test_fullbody_v2_p1_elastic.py $T/test_elastic_muscle_cpu.py"
    [contacts_ligaments_passive]="$T/test_fullbody_v2_p1_contacts.py $T/test_fullbody_v2_p1_ligaments.py $T/test_fullbody_v2_p1_passive.py"
    [p2]="$T/test_fullbody_v2_p2_fingers.py $T/test_fullbody_v2_p2_midfoot_neck.py $T/test_fullbody_v2_p2_sensors.py $T/test_fullbody_v2_p2_spine.py"
    [p3_strength_hygiene]="$T/test_fullbody_v2_p3_flex.py $T/test_fullbody_v2_p3_scapula.py $T/test_fullbody_v2_strength_variants.py $T/test_fullbody_v2_private_imports.py"
    [core]="$T/test_fullbody_v2_builder.py $T/test_fullbody_v2_ci_parity.py $T/test_fullbody_v2_p0_inertia.py $T/test_fullbody_v2_p0_symmetry.py $T/test_fullbody_v2_p1_muscle_params.py $T/test_fullbody_v2_params_data.py $T/test_fullbody_v2_solver.py"
    [biomech]="$T/test_metabolics.py $T/test_cmaes_calibration.py $T/test_joint_loads.py $T/test_subject_calibration.py $T/test_cocontraction.py"
    [mimic]="$(ls $T/test_mimic_*.py | grep -v test_mimic_cpu_mjlab_twin.py | tr '\n' ' ')"
    [directional_refs]="$T/test_fullbody_v2_directional.py $T/test_fullbody_v2_reference_data.py"
    [repo_checks]="$T/test_no_cluster_paths.py $T/test_term_catalog.py $T/test_import_footprint.py $T/test_mjlab_warning_filters.py"
    [agents_block]="$T/test_model_builder.py $T/test_terms_cpu.py $T/test_fragment_compat.py $T/test_parity.py $T/test_registry.py"
)
declare -A PID
for g in "${!SETS[@]}"; do
    python -m pytest -p no:cacheprovider -m "not mjlab" -rfEs --durations=15 \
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
