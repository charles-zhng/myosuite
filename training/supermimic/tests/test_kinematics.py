# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The method's differentiable kinematics against MuJoCo's on every supported body, couplings included."""

from __future__ import annotations

import pytest

from tests.conftest import V2_BODIES, body_model

torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")
np = pytest.importorskip("numpy")

pytestmark = pytest.mark.tier1


def _random_state(kin, batch: int, seed: int):
    info = kin.info
    rng = np.random.default_rng(seed)
    q = rng.uniform(info.q_lo, info.q_hi, (batch, kin.num_q))
    qd = rng.normal(0.0, 2.0, (batch, kin.num_q))
    quat = rng.normal(size=(batch, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    p, v, w = (rng.normal(size=(batch, 3)) for _ in range(3))
    return p, quat, v, w, q, qd


@pytest.mark.parametrize("body", ["myofullbody", *V2_BODIES])
def test_kinematics_match_mj_kinematics(body: str) -> None:
    """Every evaluated body's position, rotation and link-origin velocities equal MuJoCo's (``mj_forward``,
    ``mj_objectVelocity``) at random in-range coordinates, and the coupled joints the kinematics derives satisfy
    every active joint equality (MuJoCo's constraint residual and the polynomial evaluated here)."""
    from supermimic.kinematics import SkeletonKinematics

    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body, model_cfg

    model = body_model(body)
    m = compiled_body(model)
    kin = SkeletonKinematics(model_cfg(model).tracked_bodies, "cpu", m, torch.float64)
    info = kin.info
    eq_joints = {
        int(m.eq_obj1id[e])
        for e in range(m.neq)
        if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT) and m.eq_active0[e]
    }
    assert set(info.coupled) == eq_joints and eq_joints, (
        "every joint coupling is derived"
    )
    p, quat, v, w, q, qd = _random_state(kin, 12, 0)
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
    R = kin.canonical_root(t(quat))
    P, Rs, V, W = kin.forward(t(p), R, t(v), t(w), t(q), t(qd), all_bodies=True)
    qj, qdj = kin.full_joint_state(t(q), t(qd))
    d = mujoco.MjData(m)
    res = np.zeros(6)
    for b in range(len(q)):
        d.qpos[:] = m.qpos0
        d.qvel[:] = 0.0
        d.qpos[info.root_qadr : info.root_qadr + 7] = (*p[b], *quat[b])
        Rb = R[b].numpy() @ kin.R_off.T.numpy()
        d.qvel[info.root_dadr : info.root_dadr + 6] = (*v[b], *(Rb.T @ w[b]))
        d.qpos[info.joint_qadr] = qj[b].numpy()
        d.qvel[info.joint_dadr] = qdj[b].numpy()
        mujoco.mj_forward(m, d)
        for e in eq_joints:
            j2, c = info.coupled[e]
            x = (
                0.0
                if j2 is None
                else d.qpos[m.jnt_qposadr[j2]] - m.qpos0[m.jnt_qposadr[j2]]
            )
            xd = 0.0 if j2 is None else d.qvel[m.jnt_dofadr[j2]]
            y = d.qpos[m.jnt_qposadr[e]] - m.qpos0[m.jnt_qposadr[e]]
            yd = d.qvel[m.jnt_dofadr[e]]
            assert abs(y - np.polyval(c[::-1], x)) < 1e-9, m.joint(e).name
            assert abs(yd - np.polyval(np.polyder(c[::-1]), x) * xd) < 1e-8, m.joint(
                e
            ).name
        rows = (d.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & np.isin(
            d.efc_id, [i for i in range(m.neq) if int(m.eq_obj1id[i]) in eq_joints]
        )
        assert rows.sum() == len(eq_joints)
        assert np.abs(d.efc_pos[rows]).max() < 1e-9
        for i, name in enumerate(kin.body_names):
            bid = m.body(name).id
            np.testing.assert_allclose(
                P[b, i].numpy(), d.xpos[bid], atol=1e-9, err_msg=name
            )
            np.testing.assert_allclose(
                Rs[b, i].numpy(), d.xmat[bid].reshape(3, 3), atol=1e-9, err_msg=name
            )
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, bid, res, 0)
            np.testing.assert_allclose(
                W[b, i].numpy(), res[:3], atol=1e-8, err_msg=name
            )
            np.testing.assert_allclose(
                V[b, i].numpy(), res[3:], atol=1e-8, err_msg=name
            )


PECM1_SPHERE_WRAP = pytest.mark.xfail(
    strict=True,
    reason="g94: on the default body (fix_clavicle_length) PECM1_l's length here is 0.17644 m "
    "against MuJoCo's 0.17345 m (3.0 mm) at 1 of the 64 random states (index 28): its path "
    "wraps the PEC1hh_ellipsoid sphere (radius 22.15 mm, side site, every site outside it, "
    "nearest 5.42 mm); every muscle matches without fix_clavicle_length",
)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b, marks=PECM1_SPHERE_WRAP) if b == "myofullbody_v2" else b
        for b in ("myofullbody", *V2_BODIES)
    ],
)
def test_muscle_lengths_match_mujoco(body: str) -> None:
    """The method's muscle-tendon lengths and velocities equal MuJoCo's ``actuator_length`` / ``actuator_velocity`` at
    random in-range coordinates (side-site wraps follow MuJoCo 4.1's winding rule). The elastic body's actuation runs
    through its callbacks."""
    from myosuite.physics.elastic_muscle import install_cpu_callbacks
    from supermimic.muscle_geometry import MuscleGeometry

    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body

    m = compiled_body(body_model(body))
    geo = MuscleGeometry(m, "cpu", torch.float64)
    kin, info = geo.kin, geo.kin.info
    _, _, _, _, q, qd = _random_state(kin, 64, 1)
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
    L, Ld = (x.numpy() for x in geo.length_velocity(t(q), t(qd)))
    qj, qdj = kin.full_joint_state(t(q), t(qd))
    d = mujoco.MjData(m)
    with install_cpu_callbacks():
        for b in range(len(q)):
            d.qpos[:], d.qvel[:] = m.qpos0, 0.0
            d.qpos[info.joint_qadr] = qj[b].numpy()
            d.qvel[info.joint_dadr] = qdj[b].numpy()
            mujoco.mj_forward(m, d)
            np.testing.assert_allclose(L[b], d.actuator_length, atol=1e-6)
            np.testing.assert_allclose(Ld[b], d.actuator_velocity, atol=1e-5)


def test_inside_wrap_matches_mujoco() -> None:
    """With the side site inside the sphere the path length is MuJoCo's: a tendon from site ``a`` over a sphere
    whose side site is its centre to site ``b``, both in the equatorial plane, at random end points around the
    angle at which the straight segment touches the sphere."""
    from supermimic.muscle_geometry import wrap_inside

    r = 0.02
    m = mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody><geom name="g" type="sphere" size="{r}" contype="0" conaffinity="0"/>
        <site name="s"/><body mocap="true"><site name="a"/></body><body mocap="true"><site name="b"/></body>
        </worldbody>
        <tendon><spatial><site site="a"/><geom geom="g" sidesite="s"/><site site="b"/></spatial></tendon>
        </mujoco>"""
    )
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    n = 2000
    len0, len1 = rng.uniform(1.02 * r, 6 * r, (2, n))
    touch = np.arccos(r / len0) + np.arccos(r / len1)
    th0 = rng.uniform(-np.pi, np.pi, n)
    th1 = th0 + rng.choice((-1.0, 1.0), n) * touch * rng.uniform(0.9, 1.1, n)
    e0 = np.stack((len0 * np.cos(th0), len0 * np.sin(th0)), -1)
    e1 = np.stack((len1 * np.cos(th1), len1 * np.sin(th1)), -1)
    expected = np.empty(n)
    for i in range(n):
        d.mocap_pos[0, :2], d.mocap_pos[1, :2] = e0[i], e1[i]
        mujoco.mj_forward(m, d)
        expected[i] = d.ten_length[0]
    t0, t1 = torch.as_tensor(e0), torch.as_tensor(e1)
    wl, p = wrap_inside(t0, t1, torch.full((n,), r, dtype=torch.float64))
    straight = (t1 - t0).norm(dim=-1)
    length = torch.where(wl < 0, straight, (p - t0).norm(dim=-1) + (t1 - p).norm(dim=-1))
    np.testing.assert_allclose(length.numpy(), expected, atol=1e-6)
