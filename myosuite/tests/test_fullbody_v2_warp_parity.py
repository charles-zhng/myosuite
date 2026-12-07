"""CPU vs MuJoCo Warp parity check of the model-only suite on a model with a known answer."""

from __future__ import annotations

import mujoco
import pytest

from myosuite.biomechanics import fullbody_parity as fp

pytestmark = pytest.mark.tier2

wp = pytest.importorskip("warp")
pytest.importorskip("mujoco_warp")

# A muscle-driven pendulum: identical physics on both backends, so the rollouts may
# differ only by float32 rounding.
PENDULUM = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="link" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0" range="-1 1" damping="0.1"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.02" mass="1"/>
      <site name="ins" pos="0.03 0 -0.2"/>
    </body>
    <site name="org" pos="0.1 0 1.2"/>
  </worldbody>
  <tendon><spatial name="t"><site site="org"/><site site="ins"/></spatial></tendon>
  <actuator><muscle name="m" tendon="t" force="50"/></actuator>
</mujoco>
"""


def test_pendulum_matches_between_cpu_and_warp():
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    model = mujoco.MjModel.from_xml_string(PENDULUM)
    result = fp.warp_parity(model, steps=64, nconmax=8, njmax=16, device="cuda:0")
    assert result.metrics["ten_length_max_abs_m_step0"] < 1e-6
    assert result.metrics["qpos_max_abs_step64"] < 1e-4
    assert result.metrics["overflow"] == []
