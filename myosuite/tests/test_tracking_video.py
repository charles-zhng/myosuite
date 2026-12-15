# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured signals on the trial clock and the GL-free parts of the tracking video.

Synthetic arrays only: resampling and placement of measured signals on the rollout's
time base, body-weight normalisation, the frame-to-cursor mapping, and the refusal to
draw a recording on a body other than the one it was recorded on.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import measured_signals as ms
from myosuite.integrations import camargo2021
from myosuite.terms.metabolic_effort import MetabolicIndex
from myosuite.viz import tracking_video as tv

pytestmark = pytest.mark.tier1

TOY = """
<mujoco>
  <worldbody>
    <body name="root"><freejoint/><geom size="0.1" mass="70"/>
      <body name="shank" pos="0 0 -0.2">
        <joint name="ankle_angle_r" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="5"/>
        <site name="ins" pos="0.03 0 -0.25"/>
      </body>
      <site name="org" pos="0.03 0 -0.1"/>
    </body>
  </worldbody>
  <tendon><spatial name="t"><site site="org"/><site site="ins"/></spatial></tendon>
  <actuator><muscle name="soleus_r" tendon="t" force="1000"/></actuator>
</mujoco>
"""


# --------------------------------------------------------------------------- resampling


def test_resample_reads_the_source_at_the_target_times() -> None:
    """A 1000 Hz sine read at 50 Hz equals the sine at those times; NaN outside the span."""
    t = 118.389 + np.arange(5000) / 1000.0
    y = np.sin(2 * np.pi * 0.9 * t)
    td = np.array([118.0, 119.0, 119.013, 121.5, 124.0])
    out = ms.resample(t, y, td)
    assert np.isnan(out[0]) and np.isnan(out[-1])
    np.testing.assert_allclose(out[1:-1], np.sin(2 * np.pi * 0.9 * td[1:-1]), atol=1e-4)


def test_resample_low_pass_removes_content_above_the_cut_off() -> None:
    """A 200 Hz component vanishes with a 15 Hz low-pass; a 2 Hz one stays."""
    t = np.arange(4000) / 1000.0
    slow = np.sin(2 * np.pi * 2.0 * t)
    td = t[500:3500:20]
    out = ms.resample(
        t, slow + 0.5 * np.sin(2 * np.pi * 200.0 * t), td, lowpass_hz=15.0
    )
    np.testing.assert_allclose(out, np.sin(2 * np.pi * 2.0 * td), atol=5e-3)


def test_resample_refuses_a_non_increasing_clock() -> None:
    with pytest.raises(ValueError, match="increasing"):
        ms.resample(np.array([0.0, 0.0, 1.0]), np.zeros(3), np.array([0.5]))


def test_rollout_steps_read_the_trial_at_frame0_plus_ref_time() -> None:
    """Step k of a rollout sits at trial time frame0 + ref_time[k], wherever the trial
    clock starts; a measured signal read there is its value at that trial time."""
    frame0 = 121.815
    ref_time = 0.02 * np.arange(1, 467)
    tt = ms.trial_clock(frame0, ref_time)
    np.testing.assert_allclose(tt[[0, -1]], [121.835, 121.815 + 9.32])
    t = 118.39 + np.arange(6470) / 200.0
    f = lambda x: np.cos(2 * np.pi * x / 1.04)  # noqa: E731
    np.testing.assert_allclose(ms.resample(t, f(t), tt), f(tt), atol=1e-3)


def test_best_lag_recovers_a_known_shift() -> None:
    """A copy delayed by 40 ms is found 40 ms late (positive lag) with r near 1."""
    dt = 0.02
    t = np.arange(500) * dt
    a = np.sin(2 * np.pi * t / 1.1)
    lag, r = ms.best_lag(a, np.sin(2 * np.pi * (t - 0.04) / 1.1), dt, 0.2)
    assert lag == pytest.approx(0.04)
    assert r > 0.999


def test_on_grid_spans_the_window_at_the_rate() -> None:
    tr = ms.Trace(np.arange(1000) / 1000.0, np.arange(1000) / 1000.0, "s")
    g = ms.on_grid(tr, 200.0, (0.1, 0.5))
    assert g.time[0] == pytest.approx(0.1) and g.time[-1] == pytest.approx(0.5)
    assert len(g.time) == 81
    np.testing.assert_allclose(g.value, g.time, atol=1e-9)


# --------------------------------------------------------------------------- units


def test_body_weights_divides_by_mass_times_g() -> None:
    np.testing.assert_allclose(
        ms.body_weights(np.array([0.0, 800.0]), 800.0 / 9.81), [0.0, 1.0]
    )
    with pytest.raises(ValueError, match="positive"):
        ms.body_weights(np.ones(2), 0.0)


def test_joint_power_is_moment_times_angular_velocity() -> None:
    """Constant -1.5 N m/kg at 50 deg/s dorsiflexion absorbs 1.5 * 50 pi / 180 W/kg."""
    t = np.arange(400) * 0.005
    p = ms.joint_power(np.full_like(t, -1.5), 50.0 * t, t)
    # filtfilt edge transients on a ramp: compare the middle
    np.testing.assert_allclose(p[100:-100], -1.5 * np.radians(50.0), rtol=1e-3)


def test_agreement_of_identical_and_scaled_signals() -> None:
    t = np.linspace(0, 2, 101)
    tr = ms.Trace(t, np.sin(3 * t), "BW")
    same = ms.agreement(t, np.sin(3 * t), tr)
    assert same["r"] == pytest.approx(1.0) and same["rmse"] == pytest.approx(
        0.0, abs=1e-12
    )
    half = ms.agreement(t, 0.5 * np.sin(3 * t), tr, shape_only=True)
    assert half["rmse"] == pytest.approx(0.0, abs=1e-12)


def _recording(m: mujoco.MjModel, steps: int = 20) -> dict:
    """The fields a panel reads, of a rollout of the toy body."""
    p = MetabolicIndex.from_model(m).params
    dofs = [
        "root_vx",
        "root_vy",
        "root_vz",
        "root_wx",
        "root_wy",
        "root_wz",
        "ankle_angle_r",
    ]
    t = 0.02 * np.arange(1, steps + 1)
    q = np.zeros((steps, m.nq))
    q[:, 3] = 1.0
    q[:, 7] = np.radians(10.0) * t
    grf = np.zeros((steps, 3))
    grf[:, 0], grf[:, 2] = 50.0, 700.0
    return {
        "dof_names": np.array(dofs), "qpos": q, "ref_qpos": q.copy(), "time": t, "ref_time": t,
        "qpos_names": np.array(["root_px", "root_py", "root_pz", "root_qw", "root_qx", "root_qy",
                                "root_qz", "ankle_angle_r"]),
        "body_mass_kg": float(np.sum(m.body_mass)), "forward_axis": np.array([0.0, 1.0, 0.0]),
        "max_isometric_force": np.asarray(p.max_isometric_force),
        "optimal_fiber_length": np.asarray(p.optimal_fiber_length),
        "max_contraction_velocity": np.asarray(p.max_contraction_velocity),
        "muscle_names": np.array(["soleus_r"]), "activation": np.full((steps, 1), 0.3),
        "joint_torque_net": np.zeros((steps, m.nv)), "grf_r": grf, "grf_l": np.zeros((steps, 3)),
        "cop_r": np.zeros((steps, 3)), "cop_l": np.full((steps, 3), np.nan), "ctrl_dt": 0.02,
    }  # fmt: skip


def test_simulated_signals_in_body_weights_along_the_walking_direction() -> None:
    """Vertical force over m g; fore-aft is the force along ``forward_axis`` (here +y)."""
    m = mujoco.MjModel.from_xml_string(TOY)
    r = _recording(m)
    r["grf_r"][:, 1] = -80.0
    s = ms.simulated_signals(r, {"soleus": ("soleus_r",), "none": ("absent_r",)})
    bw = r["body_mass_kg"] * 9.81
    np.testing.assert_allclose(s["grf_vertical_r"], 700.0 / bw)
    np.testing.assert_allclose(s["grf_forward_r"], -80.0 / bw)
    np.testing.assert_allclose(s["ankle_angle_r"], 10.0 * r["time"])
    np.testing.assert_allclose(s["emg_soleus"], 0.3)
    assert "emg_none" not in s


# --------------------------------------------------------------------------- cursor


def test_cursor_column_maps_time_linearly_onto_the_axis() -> None:
    box = tv.AxisBox(100, 300, 10, 60, (5.0, 7.0))
    assert [tv.cursor_column(t, box) for t in (5.0, 6.0, 7.0)] == [100, 200, 300]
    assert tv.cursor_column(4.99, box) == -1 and tv.cursor_column(7.01, box) == -1


def test_draw_cursor_marks_only_inside_the_box() -> None:
    img = np.full((80, 400, 3), 255, np.uint8)
    out = tv.draw_cursor(img, [tv.AxisBox(100, 300, 10, 60, (0.0, 2.0))], 1.0)
    changed = np.argwhere((out != img).any(2))
    assert changed[:, 1].min() >= 199 and changed[:, 1].max() <= 200
    assert changed[:, 0].min() == 10 and changed[:, 0].max() == 60
    assert (img == 255).all()


def test_video_frames_cover_the_span_every_panel_shares() -> None:
    a = 121.835 + 0.02 * np.arange(466)
    b = 121.5 + 0.02 * np.arange(400)
    t = tv.video_times([a, b], fps=50.0)
    assert t[0] == pytest.approx(a[0]) and t[-1] <= b[-1] + 1e-9
    assert len(t) == int(np.floor((b[-1] - a[0]) / 0.02 + 1e-9)) + 1
    assert tv.nearest_step(a, t[10], 0.012) == 10
    assert tv.nearest_step(b, 200.0, 0.012) == -1
    with pytest.raises(ValueError, match="share"):
        tv.video_times([a, a + 100.0], fps=50.0)


def test_trace_axis_boxes_put_the_cursor_where_matplotlib_drew_the_time() -> None:
    """A measured step at t = 1.3 s (of 0-2 s) is drawn at the column the cursor of
    t = 1.3 s lands on (within the line's width)."""
    t = np.linspace(10.0, 12.0, 2001)
    step = ms.Trace(t, (t >= 11.3).astype(float), "BW")
    rows = [tv.TraceRow(ms.SignalSpec("x", "x", "BW"), step)] * 2
    img, boxes = tv.trace_figure(rows, [], (10.0, 12.0), (800, 300), columns=2)
    assert img.shape == (300, 800, 3)
    for b in boxes:
        band = img[b.y0 + 5 : b.y1 - 5, b.x0 + 2 : b.x1 - 2].astype(int)
        dark = (band.sum(2) < 200).sum(0)
        col = int(np.argmax(dark)) + b.x0 + 2
        assert abs(col - tv.cursor_column(11.3, b)) <= 2


# --------------------------------------------------------------------------- body check


def test_panel_accepts_the_body_it_was_recorded_on() -> None:
    m = mujoco.MjModel.from_xml_string(TOY)
    r = _recording(m)
    p = tv.Panel("toy", m, r, ms.trial_clock(100.0, r["ref_time"]))
    assert p.trial_time[0] == pytest.approx(100.02)


@pytest.mark.parametrize(
    ("field", "change", "match"),
    [
        (
            "max_isometric_force",
            lambda r: r["max_isometric_force"] * 1.1,
            "max_isometric_force",
        ),
        ("body_mass_kg", lambda r: r["body_mass_kg"] + 1.0, "mass"),
        (
            "dof_names",
            lambda r: np.array([*r["dof_names"][:6], "knee_angle_r"]),
            "dofs",
        ),
    ],
)
def test_panel_refuses_a_body_other_than_the_recorded_one(
    field: str, change, match: str
) -> None:
    """A recording whose muscles, mass or joints differ from the body is not drawn."""
    m = mujoco.MjModel.from_xml_string(TOY)
    r = _recording(m)
    r[field] = change(r)
    with pytest.raises(ValueError, match=match):
        tv.Panel("toy", m, r, r["ref_time"])


def test_panel_needs_one_trial_time_per_step() -> None:
    m = mujoco.MjModel.from_xml_string(TOY)
    r = _recording(m)
    with pytest.raises(ValueError, match="one trial time"):
        tv.Panel("toy", m, r, r["ref_time"][:-1])


def test_video_needs_two_to_four_panels(tmp_path: Path) -> None:
    m = mujoco.MjModel.from_xml_string(TOY)
    r = _recording(m)
    p = tv.Panel("toy", m, r, r["ref_time"])
    with pytest.raises(ValueError, match="2 to 4"):
        tv.render_tracking_video(tmp_path / "x.mp4", [p], [], "t")


# --------------------------------------------------------------------------- split layout

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "render_tracking_video.py"


def _split_panels(m: mujoco.MjModel) -> list[tv.Panel]:
    """Two toy panels whose simulated vertical force differs by a factor of 3."""
    out = []
    for i, scale in enumerate((0.5, 1.5)):
        r = _recording(m, steps=101)
        p = tv.Panel(f"body {i}", m, r, ms.trial_clock(10.0, r["ref_time"]))
        p.simulated["grf_vertical_r"] = scale * np.sin(np.pi * (p.trial_time - 10.0))
        out.append(p)
    return out


def _is_colour(img: np.ndarray, hex_colour: str) -> np.ndarray:
    rgb = np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)])
    return np.abs(img.astype(int) - rgb).sum(2) < 60


def test_shared_limits_cover_every_panel_and_the_measured_signal() -> None:
    """Each metric gets one y range covering both panels' and the measured values."""
    m = mujoco.MjModel.from_xml_string(TOY)
    panels = _split_panels(m)
    t = np.linspace(9.0, 13.0, 401)
    rows = [tv.TraceRow(ms.SignalSpec("grf_vertical_r", "v", "BW"),
                        ms.Trace(t, np.full_like(t, 0.2), "BW"))]  # fmt: skip
    ((lo, hi),) = tv.shared_limits(rows, panels, (10.02, 12.0))
    assert lo <= -1.5 * 0.99 and hi >= 1.5 * 0.99
    assert lo > -1.8 and hi < 1.8


def test_split_traces_draw_only_their_own_body_on_shared_axes() -> None:
    """Left column: blue simulated curve and no red; right column the reverse. The
    measured constant sits on the same pixel row in both columns (shared limits)."""
    m = mujoco.MjModel.from_xml_string(TOY)
    panels = _split_panels(m)
    t = np.linspace(9.0, 13.0, 401)
    rows = [tv.TraceRow(ms.SignalSpec("grf_vertical_r", "v", "BW"),
                        ms.Trace(t, np.full_like(t, 0.2), "BW"))]  # fmt: skip
    cols = tv.split_traces(rows, panels, (10.02, 12.0), (400, 300))
    assert len(cols) == 2
    (left, lbox), (right, rbox) = cols
    assert left.shape == right.shape == (300, 400, 3)
    own, other = tv.PANEL_COLOURS[0], tv.PANEL_COLOURS[1]
    assert _is_colour(left, own).sum() > 50 and _is_colour(left, other).sum() == 0
    assert _is_colour(right, other).sum() > 50 and _is_colour(right, own).sum() == 0
    rows_black = []
    for img, (b,) in ((left, lbox), (right, rbox)):
        band = img[b.y0 + 2 : b.y1 - 2, b.x0 + 2 : b.x1 - 2].astype(int)
        rows_black.append(int(np.argmax((band.sum(2) < 150).sum(1))) + b.y0 + 2)
    assert abs(rows_black[0] - rows_black[1]) <= 1


def test_cursor_and_legend_keep_model_curves_identifiable() -> None:
    """The time cursor is not drawn in a model-curve colour (in the split layout the
    right half's model curve is red), and the split legend names the coloured curve."""
    img = np.full((20, 20, 3), 255, dtype=np.uint8)
    box = tv.AxisBox(0, 19, 0, 19, (0.0, 1.0))
    out = tv.draw_cursor(img, [box], 0.5)
    for hex_colour in (*tv.PANEL_COLOURS, "#000000"):
        assert not _is_colour(out, hex_colour).any()
    assert "model" in tv.SPLIT_LEGEND and "measured" in tv.SPLIT_LEGEND


def test_agreement_label_names_r_and_rmse() -> None:
    row = tv.TraceRow(ms.SignalSpec("knee_angle_r", "Right knee flexion", "deg"))
    assert tv.agreement_label(row, {"r": 0.987, "rmse": 3.04}) == (
        "Right knee flexion (deg)\nvs measured: r 0.99, RMSE 3.04"
    )
    assert tv.agreement_label(row, None) == "Right knee flexion (deg)\nnot measured"


def test_split_video_needs_two_panels(tmp_path: Path) -> None:
    m = mujoco.MjModel.from_xml_string(TOY)
    p = _split_panels(m)
    with pytest.raises(ValueError, match="2 panels"):
        tv.render_split_video(tmp_path / "x.mp4", p[:1], [], "t", [{}])


def _gl_available() -> bool:
    try:
        mujoco.Renderer(mujoco.MjModel.from_xml_string(TOY), 32, 32).close()
    except Exception:  # noqa: BLE001
        return False
    return True


@pytest.mark.skipif(not _gl_available(), reason="no OpenGL context")
def test_split_video_frame_has_one_half_per_body(tmp_path: Path) -> None:
    """The frame is two equal halves; each carries its body's colour stripe only."""
    import imageio.v2 as imageio

    m = mujoco.MjModel.from_xml_string(TOY)
    panels = _split_panels(m)
    t = np.linspace(9.0, 13.0, 401)
    rows = [tv.TraceRow(ms.SignalSpec("grf_vertical_r", "v", "BW"),
                        ms.Trace(t, np.full_like(t, 0.2), "BW"))]  # fmt: skip
    info = tv.render_split_video(tmp_path / "x.mp4", panels, rows, "toy", [{}, {}],
                                 view_size=(240, 180), plot_width=200, max_frames=3)  # fmt: skip
    assert info["frames"] == 3 and info["layout"] == "split"
    frame = imageio.get_reader(str(tmp_path / "x.mp4")).get_data(0)
    w = frame.shape[1] // 2
    assert w == info["half_width"]
    for i, colour in enumerate(tv.PANEL_COLOURS[:2]):
        half = frame[:, i * w : (i + 1) * w]
        other = frame[:, (1 - i) * w : (2 - i) * w]
        assert _is_colour(half[:, :6], colour).sum() > 100
        assert _is_colour(other, colour).sum() < 20


def _script():
    import importlib.util  # noqa: PLC0415
    import sys  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("render_tracking_video", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_script_metric_flag_selects_the_rows() -> None:
    """``--metrics`` picks the plotted signals; the split default is the four of the
    comparison videos; unknown names are refused."""
    s = _script()
    base = ["--out", "x.mp4", "--panel", "a", "a.npz", "--panel", "b", "b.npz"]
    args = s.build_parser().parse_args(base)
    assert s.chosen_metrics(args) == list(s.SPLIT_METRICS)
    assert s.SPLIT_METRICS == ("grf_vertical_r", "grf_forward_r", "knee_angle_r",
                               "ankle_power_r")  # fmt: skip
    args = s.build_parser().parse_args(
        [*base, "--metrics", "hip_flexion_r", "emg_soleus"]
    )
    rows = s.metric_rows({}, s.chosen_metrics(args))
    assert [r.spec.key for r in rows] == ["hip_flexion_r", "emg_soleus"]
    assert rows[1].shape_only and not rows[0].shape_only
    with pytest.raises(SystemExit):
        s.build_parser().parse_args([*base, "--metrics", "nonsense"])


def test_script_layout_defaults_to_split_for_two_bodies() -> None:
    s = _script()
    two = ["--out", "x.mp4", "--panel", "a", "a.npz", "--panel", "b", "b.npz"]
    assert s.chosen_layout(s.build_parser().parse_args(two)) == "split"
    three = [*two, "--panel", "c", "c.npz"]
    assert s.chosen_layout(s.build_parser().parse_args(three)) == "overlay"
    over = s.build_parser().parse_args([*two, "--layout", "overlay"])
    assert s.chosen_layout(over) == "overlay"
    assert len(s.chosen_metrics(over)) == len(s.METRICS)


# --------------------------------------------------------------------------- Camargo reader


def _write(path: Path, cols: dict[str, np.ndarray]) -> None:
    rows = np.stack(list(cols.values()), 1)
    lines = [",".join(cols)] + [",".join(f"{v:.6f}" for v in r) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def test_camargo_trial_series_units_signs_and_clock(tmp_path: Path) -> None:
    """Belt force in body weights (vertical vy, forward -vz), knee negated, all on the
    files' Header clock; EMG as a non-negative envelope."""
    tf = 50.0 + np.arange(2000) / 1000.0
    tk = 50.0 + np.arange(400) / 200.0
    z = np.zeros_like(tf)
    fp = {"Header": tf}
    for s, vy in (("R", 700.0), ("L", 350.0)):
        fp.update({f"Treadmill_{s}_vx": z, f"Treadmill_{s}_vy": np.full_like(tf, vy),
                   f"Treadmill_{s}_vz": np.full_like(tf, 70.0)})  # fmt: skip
    _write(tmp_path / "fp_data.csv", fp)
    ang = 0.5 * np.sin(2 * np.pi * (tk - 50.0))
    _write(tmp_path / "ik_data.csv", {"Header": tk, "hip_flexion_r": 20.0 + 0 * tk,
                                      "knee_angle_r": -30.0 + 0 * tk, "ankle_angle_r": ang})  # fmt: skip
    _write(
        tmp_path / "id_data.csv",
        {"Header": tk, "ankle_angle_r_moment": np.full_like(tk, -70.0)},
    )
    rng = np.random.default_rng(0)
    _write(
        tmp_path / "emg_data.csv",
        {"Header": tf, "soleus": 1e-4 * rng.standard_normal(len(tf))},
    )
    out = camargo2021.read_trial_series(tmp_path, 700.0 / 9.81)
    np.testing.assert_allclose(out["grf_vertical_r"].value, 1.0)
    np.testing.assert_allclose(out["grf_vertical_l"].value, 0.5)
    np.testing.assert_allclose(out["grf_forward_r"].value, -0.1)
    np.testing.assert_allclose(out["knee_angle_r"].value, 30.0)
    np.testing.assert_allclose(out["hip_flexion_r"].time, tk)
    np.testing.assert_allclose(out["grf_vertical_r"].time, tf)
    assert out["ankle_power_r"].unit == "W/kg"
    assert (out["emg_soleus"].value >= 0).all() and out["emg_soleus"].value.max() > 0


def test_muscle_paths_coloured_by_activation_through_their_tendon() -> None:
    """The toy muscle drives tendon 0; activation 0 and 1 give the two end colours."""
    m = mujoco.MjModel.from_xml_string(TOY)
    cols, tendons = tv.muscle_tendons(m, ["absent_r", "soleus_r"])
    assert cols.tolist() == [1] and tendons.tolist() == [0]
    rgba = tv.activation_rgba(np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(rgba[0], tv.PATH_RELAXED)
    np.testing.assert_allclose(rgba[1:], [tv.PATH_ACTIVE] * 2)
