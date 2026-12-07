#!/bin/bash
# Python 3.12 venv for myofullbody_v2: MuJoCo / mujoco-warp 4.1.0, patched mjlab main, dev myo_sim.
# Run on a login node (needs network) from the repo root. The mjlab fork is expected at ../mjlab
# on branch myosuite-mj41 (mujocolab/mjlab 447b0edb + MuJoCo 4.1 pin, "discrete", Simulation.set_callbacks).
# Overrides (requirements/fullbody-v2-overrides.txt) replace: myo-sim<0.3 (myosuite) with dev myo_sim,
# mujoco<4 (myo_sim), mujoco-warp<4 (myosuite[mjlab]) and mjviser<0.0.17 (myosuite; mjlab needs >=0.0.17).
# Tests and the OpenSim comparison need external reference data: myosuite/core/fullbody_v2/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
MJLAB_DIR=${MJLAB_DIR:-../mjlab}
# cu130 torch: the cluster GPU driver (610.x) supports CUDA 13, so the default (CUDA 13) warp-lang wheel works.
TORCH_BACKEND=${TORCH_BACKEND:-cu130}

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[mjlab,musclemimic,dev]" -e "$MJLAB_DIR" \
    "musclemimic_models==1.0.6" "mujoco==4.1.0" "mujoco-warp==4.1.0" \
    pytest-xvfb ipython usd-core onnx pre-commit \
    --override requirements/fullbody-v2-overrides.txt --torch-backend="$TORCH_BACKEND"
python -c "import mujoco, mujoco_warp, warp, torch; print(mujoco.__version__, mujoco_warp.__version__, warp.__version__, torch.__version__, torch.version.cuda)"
