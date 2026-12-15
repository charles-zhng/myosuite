# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Side-by-side video of recorded tracking rollouts against one measured trial.

Each panel replays a rollout recorded by ``scripts/eval_fullbody_v2_biomech.py
--save-rollout`` on the body it was recorded with: the recorded ``qpos`` drives the
body, the recorded ``ref_qpos`` a translucent copy of the same body (the reference
motion), the recorded ground forces arrows at their centres of pressure, and the
recorded activations colour the muscle paths. Nothing is simulated.

Below the bodies, time traces of the simulated signals against the measured ones
(:mod:`myosuite.biomechanics.measured_signals`) carry a cursor at the current time.
All panels and traces share the trial clock; video frame ``i`` shows trial time
``t0 + i / fps * speed`` and each panel the recorded step nearest to it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics.measured_signals import SignalSpec, Trace, peak_normalised
from myosuite.biomechanics.rollout_record import check_rebuilt_body

GHOST_RGBA = (0.35, 0.65, 1.0, 0.28)
"""Colour of the reference-motion copy of the body (drawn at the body's horizontal root
position, so posture is compared; the root drift is printed per frame)."""

PATH_RELAXED = (0.05, 0.05, 0.05, 1.0)
PATH_ACTIVE = (0.95, 0.3, 0.3, 1.0)
"""Muscle-path colours at zero and full activation (as ``viz.blender_render``)."""

ARROW_RGBA = (0.1, 0.8, 0.2, 0.9)
"""Colour of the simulated ground-force arrows."""

ARROW_M_PER_BW = 1.0
"""Arrow length per body weight of ground force [m]."""

PANEL_COLOURS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")
"""Line colours of panels 1-4 in the traces; measured data are black."""

PANEL_COLOURS_RGB = tuple(
    tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in PANEL_COLOURS
)
""":data:`PANEL_COLOURS` as 0-255 RGB (the stripe left of each body image)."""

LEGEND = (
    "blue ghost: reference clip, moved to the body's horizontal root position | green arrows: simulated ground force | "
    "muscle path: black (a = 0) to red (a = 1) | black curves: measured"
)
"""Key printed in the top right of every frame."""

MAX_SCENE_GEOMS = 20000
"""Scene capacity: the body, its muscle paths, the reference copy and the arrows."""


@dataclass
class Panel:
    """One recorded rollout and the body it was recorded on.

    Attributes:
        label: What the panel shows (body version, reward, seed).
        model: Compiled body, checked against the recording on construction.
        recording: Rollout (:func:`~myosuite.biomechanics.rollout_record.load_rollout`).
        trial_time: ``(T,)`` trial-clock time of each recorded step [s].
        simulated: Signal key -> ``(T,)`` values on the recorded steps.
    """

    label: str
    model: mujoco.MjModel
    recording: dict[str, Any]
    trial_time: np.ndarray
    simulated: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_rebuilt_body(self.model, self.recording, self.label)
        self.trial_time = np.asarray(self.trial_time, dtype=float)
        if len(self.trial_time) != len(self.recording["qpos"]):
            raise ValueError(f"{self.label}: one trial time per recorded step needed")


@dataclass(frozen=True)
class TraceRow:
    """One axis of the trace figure.

    Attributes:
        spec: Signal key, title and unit.
        measured: Measured signal on the trial clock (``None``: not recorded).
        shape_only: Divide every curve by its peak inside the plotted window (EMG
            envelopes in volts against activations).
    """

    spec: SignalSpec
    measured: Trace | None = None
    shape_only: bool = False


@dataclass(frozen=True)
class AxisBox:
    """Pixel box of one trace axis and its time range.

    Attributes:
        x0: Left pixel column of the plotting area.
        x1: Right pixel column.
        y0: Top pixel row.
        y1: Bottom pixel row.
        xlim: ``(t_left, t_right)`` [s] shown between ``x0`` and ``x1``.
    """

    x0: int
    x1: int
    y0: int
    y1: int
    xlim: tuple[float, float]


def video_times(
    trial_times: Sequence[np.ndarray], fps: float, speed: float = 1.0
) -> np.ndarray:
    """Trial-clock time of each video frame: the span every panel covers.

    Args:
        trial_times: Per panel, the trial time of each recorded step [s].
        fps: Video frame rate [1/s].
        speed: Trial seconds per video second.

    Returns:
        ``(F,)`` increasing times [s].

    Raises:
        ValueError: If the panels share no time.
    """
    t0 = max(float(np.min(t)) for t in trial_times)
    t1 = min(float(np.max(t)) for t in trial_times)
    if t1 <= t0:
        raise ValueError("the panels' recordings share no trial time")
    dt = speed / fps
    return t0 + dt * np.arange(int(np.floor((t1 - t0) / dt + 1e-9)) + 1)


def nearest_step(trial_time: np.ndarray, t: float, tolerance_s: float) -> int:
    """Index of the recorded step nearest to trial time *t*; -1 if none within *tolerance_s*."""
    tt = np.asarray(trial_time, dtype=float)
    k = int(np.argmin(np.abs(tt - t)))
    return k if abs(tt[k] - t) <= tolerance_s else -1


def cursor_column(t: float, box: AxisBox) -> int:
    """Pixel column of time *t* inside *box*; -1 outside its time range."""
    lo, hi = box.xlim
    if not lo <= t <= hi or hi <= lo:
        return -1
    return int(round(box.x0 + (t - lo) / (hi - lo) * (box.x1 - box.x0)))


def draw_cursor(image: np.ndarray, boxes: Sequence[AxisBox], t: float,
                rgb: tuple[int, int, int] = (220, 30, 30)) -> np.ndarray:  # fmt: skip
    """Copy of *image* with a vertical line at time *t* in every axis box."""
    out = image.copy()
    for b in boxes:
        c = cursor_column(t, b)
        if c >= 0:
            out[b.y0 : b.y1 + 1, max(c - 1, 0) : c + 1] = rgb
    return out


def trace_figure(
    rows: Sequence[TraceRow],
    panels: Sequence[Panel],
    window: tuple[float, float],
    size_px: tuple[int, int],
    columns: int = 4,
    dpi: int = 100,
) -> tuple[np.ndarray, list[AxisBox]]:
    """Static image of all traces and the pixel box of each axis.

    Args:
        rows: Axes, filled row by row.
        panels: Panels whose ``simulated[row.spec.key]`` are drawn in
            :data:`PANEL_COLOURS`.
        window: Trial-clock span shown [s].
        size_px: ``(width, height)`` of the image.
        columns: Axes per figure row.
        dpi: Figure resolution.

    Returns:
        ``(H, W, 3)`` uint8 image and one :class:`AxisBox` per row (time 0 at
        ``window[0]`` is labelled as 0 s).
    """
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    w, h = size_px
    n_rows = int(np.ceil(len(rows) / columns))
    fig, axes = plt.subplots(n_rows, columns, figsize=(w / dpi, h / dpi), dpi=dpi,
                             squeeze=False, sharex=True)  # fmt: skip
    t0, t1 = window
    for ax, row in zip(axes.flat, rows, strict=False):
        sel = None
        if row.measured is not None:
            tm = np.asarray(row.measured.time)
            sel = (tm >= t0) & (tm <= t1)
            y = np.asarray(row.measured.value)[sel]
            if row.shape_only:
                y = peak_normalised(y)
            ax.plot(tm[sel] - t0, y, color="black", lw=1.4, label="measured")
        peaks = []
        for p, colour in zip(panels, PANEL_COLOURS, strict=False):
            y = p.simulated.get(row.spec.key)
            if y is None:
                continue
            win = (p.trial_time >= t0) & (p.trial_time <= t1)
            peaks.append(float(np.nanmax(y[win])) if win.any() else float("nan"))
            yy = peak_normalised(y, win) if row.shape_only else y
            ax.plot(p.trial_time[win] - t0, yy[win], color=colour, lw=1.1)
        unit = "/ peak in window" if row.shape_only else row.spec.unit
        title = row.spec.title + ("" if row.measured is not None else " (not measured)")
        if row.shape_only and peaks:
            title += "  peak a " + " / ".join(f"{v:.2f}" for v in peaks)
        ax.set_title(title, fontsize=8, pad=2)
        ax.set_ylabel(unit, fontsize=7, labelpad=1)
        ax.tick_params(labelsize=6, pad=1)
        ax.set_xlim(0.0, t1 - t0)
        ax.grid(alpha=0.25, lw=0.5)
    for ax in list(axes.flat)[len(rows) :]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("time in window [s]", fontsize=7, labelpad=1)
    fig.tight_layout(pad=0.4, h_pad=0.3, w_pad=0.4)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    boxes = []
    for ax in list(axes.flat)[: len(rows)]:
        x0, y0, x1, y1 = ax.get_window_extent().extents
        boxes.append(AxisBox(int(round(x0)), int(round(x1)), int(round(h - y1)),
                             int(round(h - y0)), (t0, t1)))  # fmt: skip
    plt.close(fig)
    return image, boxes


# --------------------------------------------------------------------------- bodies


def muscle_tendons(
    model: mujoco.MjModel, names: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """(recorded column, tendon id) of every recorded muscle acting through a tendon."""
    cols, tendons = [], []
    for i, n in enumerate(names):
        a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(n))
        if a >= 0 and model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            cols.append(i)
            tendons.append(int(model.actuator_trnid[a, 0]))
    return np.asarray(cols, dtype=int), np.asarray(tendons, dtype=int)


def activation_rgba(activation: np.ndarray) -> np.ndarray:
    """``(N, 4)`` path colours: MyoSuite's viewer scale, ``a ** 0.25`` from near black to red."""
    a = np.clip(np.asarray(activation, dtype=float), 0.0, 1.0)[:, None] ** 0.25
    lo, hi = np.asarray(PATH_RELAXED), np.asarray(PATH_ACTIVE)
    return lo + (hi - lo) * a


class PanelRenderer:
    """Offscreen images of one panel: body, reference copy, force arrows.

    Args:
        panel: Panel to draw.
        width: Image width [px].
        height: Image height [px].
    """

    def __init__(self, panel: Panel, width: int, height: int) -> None:
        self.panel, m = panel, panel.model
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
        self.renderer = mujoco.Renderer(
            m, height=height, width=width, max_geom=MAX_SCENE_GEOMS
        )
        self.data, self.ghost = mujoco.MjData(m), mujoco.MjData(m)
        self.opt = mujoco.MjvOption()
        self.ghost_opt = mujoco.MjvOption()
        self.ghost_opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
        self.pert = mujoco.MjvPerturb()
        r = panel.recording
        self.cols, self.tendons = muscle_tendons(m, [str(n) for n in r["muscle_names"]])
        fwd = np.asarray(r["forward_axis"], dtype=float)
        self.heading_deg = float(np.degrees(np.arctan2(fwd[1], fwd[0])))
        self.mass = float(r["body_mass_kg"])

    def close(self) -> None:
        """Release the GL context."""
        self.renderer.close()

    def camera(self, k: int, view: str, distance: float = 2.5) -> mujoco.MjvCamera:
        """Free camera at the pelvis height, following the root horizontally.

        ``view``: ``"sagittal"`` (from the body's right side) or ``"frontal"`` (from in front).
        """
        q = np.asarray(self.panel.recording["qpos"])[k]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (q[0], q[1], 0.9)
        cam.distance = distance
        cam.azimuth = self.heading_deg + (90.0 if view == "sagittal" else 180.0)
        cam.elevation = -8.0
        return cam

    def _arrows(self, k: int) -> None:
        r, scn = self.panel.recording, self.renderer.scene
        for s in "rl":
            f, p = np.asarray(r[f"grf_{s}"])[k], np.asarray(r[f"cop_{s}"])[k]
            if (
                not np.all(np.isfinite(p))
                or np.linalg.norm(f) < 0.02 * self.mass * 9.81
            ):
                continue
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                                np.zeros(9), np.asarray(ARROW_RGBA, np.float32))  # fmt: skip
            tip = p + f / (self.mass * 9.81) * ARROW_M_PER_BW
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.02, p, tip)
            scn.ngeom += 1

    def render(self, k: int, view: str = "sagittal") -> np.ndarray:
        """``(H, W, 3)`` image of recorded step *k*."""
        m, r, d = self.panel.model, self.panel.recording, self.data
        d.qpos[:] = np.asarray(r["qpos"])[k]
        if len(self.cols):
            m.tendon_rgba[self.tendons] = activation_rgba(
                np.asarray(r["activation"])[k, self.cols]
            )
        mujoco.mj_fwdPosition(m, d)
        self.ghost.qpos[:] = np.asarray(r["ref_qpos"])[k]
        self.ghost.qpos[:2] = d.qpos[:2]
        mujoco.mj_kinematics(m, self.ghost)
        self.renderer.update_scene(
            d, camera=self.camera(k, view), scene_option=self.opt
        )
        scn = self.renderer.scene
        first = scn.ngeom
        mujoco.mjv_addGeoms(m, self.ghost, self.ghost_opt, self.pert,
                            int(mujoco.mjtCatBit.mjCAT_DYNAMIC), scn)  # fmt: skip
        for i in range(first, scn.ngeom):
            scn.geoms[i].rgba[:] = GHOST_RGBA
        self._arrows(k)
        return self.renderer.render().copy()


# --------------------------------------------------------------------------- video


def _text(
    image: np.ndarray, lines: Sequence[tuple[tuple[int, int], str, int]]
) -> np.ndarray:
    """*image* with text ``(xy, string, size)`` drawn in black."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    im = Image.fromarray(image)
    draw = ImageDraw.Draw(im)
    for xy, s, size in lines:
        draw.text(xy, s, fill=(0, 0, 0), font=ImageFont.load_default(size=size))
    return np.asarray(im)


def render_tracking_video(
    out: str | Path,
    panels: Sequence[Panel],
    rows: Sequence[TraceRow],
    title: str,
    fps: float = 50.0,
    speed: float = 1.0,
    panel_size: tuple[int, int] = (560, 420),
    frontal: bool = True,
    trace_height: int = 640,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Write the side-by-side mp4 and return what it shows.

    Args:
        out: ``.mp4`` path.
        panels: 2 to 4 panels.
        rows: Trace axes under the bodies.
        title: Top line (clip, source, speed).
        fps: Video frame rate.
        speed: Trial seconds per video second.
        panel_size: ``(width, height)`` of each sagittal body image.
        frontal: Add a frontal view (two thirds of the height) under each sagittal one.
        trace_height: Height of the trace figure [px].
        max_frames: Stop after this many frames (``None``: the whole common span).

    Returns:
        ``frames``, ``window_s`` (trial-clock span), ``fps``, ``speed``, ``panels``.

    Raises:
        ValueError: If there are not 2 to 4 panels.
    """
    import imageio.v2 as imageio  # noqa: PLC0415

    if not 2 <= len(panels) <= 4:
        raise ValueError("a video needs 2 to 4 panels")
    times = video_times([p.trial_time for p in panels], fps, speed)
    if max_frames is not None:
        times = times[:max_frames]
    pw, ph = panel_size
    fh = (2 * ph) // 3 if frontal else 0
    head = 50
    width = pw * len(panels)
    trace_height += (-(head + 40 + ph + fh + trace_height)) % 16  # codec macro blocks
    traces, boxes = trace_figure(
        rows, panels, (float(times[0]), float(times[-1])), (width, trace_height)
    )
    tol = 0.6 * max(float(np.median(np.diff(p.trial_time))) for p in panels)
    sag = [PanelRenderer(p, pw, ph) for p in panels]
    fro = [PanelRenderer(p, pw, fh) for p in panels] if frontal else []
    height = head + 40 + ph + fh + trace_height
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", format="FFMPEG",
                                ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "20"])  # fmt: skip
    try:
        for t in times:
            frame = np.full((height, width, 3), 255, dtype=np.uint8)
            text = [((8, 6), f"{title}    t = {t - times[0]:5.2f} s", 18),
                    ((8, 30), LEGEND, 12)]  # fmt: skip
            for i, p in enumerate(panels):
                x = i * pw
                k = nearest_step(p.trial_time, float(t), tol)
                text.append(((x + 8, head), p.label, 13))
                if k < 0:
                    continue
                q, rq = p.recording["qpos"][k], p.recording["ref_qpos"][k]
                drift = float(np.linalg.norm(np.asarray(q[:2]) - np.asarray(rq[:2])))
                text.append(
                    ((x + 8, head + 20), f"root {drift:.2f} m from reference", 12)
                )
                y = head + 40
                frame[y : y + ph, x : x + pw] = sag[i].render(k, "sagittal")
                if frontal:
                    frame[y + ph : y + ph + fh, x : x + pw] = fro[i].render(
                        k, "frontal"
                    )
                frame[y : y + ph + fh, x : x + 3] = PANEL_COLOURS_RGB[i]
            frame[head + 40 + ph + fh : head + 40 + ph + fh + trace_height] = (
                draw_cursor(traces, boxes, float(t))
            )
            writer.append_data(_text(frame, text))
    finally:
        writer.close()
        for r in (*sag, *fro):
            r.close()
    return {
        "frames": len(times),
        "window_s": [float(times[0]), float(times[-1])],
        "fps": fps,
        "speed": speed,
        "panels": [p.label for p in panels],
    }


def panel_rows(
    measured: Mapping[str, Trace] | None,
    specs: Sequence[SignalSpec],
    emg_channels: Sequence[tuple[str, str]] = (),
) -> list[TraceRow]:
    """Trace axes for *specs* and EMG channels ``(channel, title)``, measured where present."""
    measured = measured or {}
    rows = [TraceRow(s, measured.get(s.key)) for s in specs]
    rows += [TraceRow(SignalSpec(f"emg_{ch}", title, "activation"),
                      measured.get(f"emg_{ch}"), shape_only=True)
             for ch, title in emg_channels]  # fmt: skip
    return rows
