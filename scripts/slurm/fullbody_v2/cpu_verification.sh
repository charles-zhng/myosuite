#!/bin/bash
#SBATCH --job-name=fbv2_cpu_verify
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# AGENTS.md verification block (CPU) on the MuJoCo 4.1 venv.
# Submit from the repo root: scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/cpu_verification.sh
set -uo pipefail
REPO=${MYOSUITE_ROOT:?see scripts/slurm/fullbody_v2/README.md}
cd "$REPO"
source "${MYOSUITE_VENV:-$REPO/.venv}/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate ${MYOSUITE_VENV:-$REPO/.venv} or find python"; exit 1; }
export MUJOCO_GL=egl
git log -1 --format='myosuite %H %s'
python -c "import mujoco; print('mujoco', mujoco.__version__)"
rc=0
for t in test_model_builder test_terms_cpu test_fragment_compat test_parity test_registry; do
    echo "=== $t ==="
    python -m pytest -p no:cacheprovider "myosuite/tests/$t.py" -q -rfEs --durations=10 || rc=1
done
echo "EXIT rc=$rc"
