#!/bin/bash
#SBATCH --job-name=fbv2_stack_smoke
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
# Stack go/no-go on MuJoCo / mujoco-warp 4.1 + patched mjlab, then the mjlab twin tests.
# Submit from the repo root: scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/gpu_stack_smoke.sh
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${MYOSUITE_ROOT:?see scripts/slurm/fullbody_v2/README.md}
cd "$REPO"
source "${MYOSUITE_VENV:-$REPO/.venv}/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate ${MYOSUITE_VENV:-$REPO/.venv} or find python"; exit 1; }
export MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
nvidia-smi --query-gpu=name,driver_version --format=csv
nvidia-smi | grep "CUDA Version"
git log -1 --format='myosuite %H %s'

echo "=== stack smoke ==="
python -u scripts/slurm/fullbody_v2/stack_smoke.py --num-envs 64 --steps 200
smoke=$?

echo "=== pytest twins ==="
python -m pytest -p no:cacheprovider myosuite/tests/test_mjlab_cpu_twins.py -q -rfEs --durations=15
twins=$?

echo "=== pytest mjlab mimic ==="
python -m pytest -p no:cacheprovider -m "mjlab and not slow" -q -rfEs --durations=15 \
    myosuite/tests/test_mimic_cpu_mjlab_twin.py myosuite/tests/test_musclemimic_backend_parity.py \
    myosuite/tests/test_mjlab_physics_options.py myosuite/tests/test_mjlab_mimic_reset_termination.py \
    myosuite/tests/test_mimic_reset_bins_mjlab.py myosuite/tests/test_cocontraction.py \
    myosuite/tests/test_fullbody_obs_torch.py myosuite/tests/test_mjlab_onnx_bridge_obs.py
mimic=$?

echo "=== pytest mjlab (patched files) ==="
MJLAB_DIR=$(python -c "import mjlab, pathlib; print(pathlib.Path(mjlab.__file__).resolve().parents[2])")
git -C "$MJLAB_DIR" log -1 --format='mjlab %H %s'
(cd "$MJLAB_DIR" && python -m pytest -p no:cacheprovider -q -rfEs tests/test_sim.py tests/test_sim_data.py \
    tests/test_entity_data.py tests/test_differential_ik_action.py tests/test_raycast_sensor.py tests/test_tactile_sensor.py)
mjlab_tests=$?
# test_depth_matches_sphere_distance calls pytest.approx on a CUDA tensor; run the tactile tests on CPU too.
(cd "$MJLAB_DIR" && FORCE_CPU=1 python -m pytest -p no:cacheprovider -q -rfEs tests/test_tactile_sensor.py)
mjlab_cpu_tests=$?
echo "EXIT smoke=$smoke twins=$twins mimic=$mimic mjlab=$mjlab_tests mjlab_cpu=$mjlab_cpu_tests"
