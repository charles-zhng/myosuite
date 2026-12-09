#!/bin/bash
#SBATCH --job-name=w5_scap_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# P3.14 scapula_glide: CPU biomechanics scorecards (static, functional, wraps, opensim) of the
# default v2 and the scapula_glide variants, in parallel.
# MODELS: verify_fullbody_biomech --model values; PYMOD: folder holding the variant callables.
# Submit from the worktree root: scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/w5_scapula_cpu.sh
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
OUT=${OUT:-$BASE/scorecards/w5_p3/scapula/cpu_${SLURM_JOB_ID:-local}}
PYMOD=${PYMOD:?folder with w5b_models.py}
MODELS=${MODELS:-v2 w5b_models:coupled w5b_models:spring_contact w5b_models:free_contact}
CHECKS=${CHECKS:-static,functional,wraps,opensim}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
export PYTHONPATH=$REPO:$PYMOD
export MUJOCO_GL=egl
mkdir -p "$OUT"
git log -1 --format='myosuite %H %s'
python -c "import myosuite, mujoco; print(myosuite.__file__, 'mujoco', mujoco.__version__)"
rc=0
pids=()
for m in $MODELS; do
    tag=${m//:/_}
    python -u scripts/verify_fullbody_biomech.py --model "$m" --checks "$CHECKS" \
        --out "$OUT/${tag}.json" > "$OUT/${tag}.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for m in $MODELS; do
    tag=${m//:/_}
    echo "=== $m ==="
    grep -v "^$" "$OUT/${tag}.log" | tail -25
done
echo "EXIT rc=$rc scorecards in $OUT"
