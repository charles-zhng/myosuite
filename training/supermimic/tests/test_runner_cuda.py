# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The CUDA graphs of the SuperMimic runner: the capture wrapper replays what it captured, a tiny run
captures both updates and the collection step, keeps its learning-rate tensors on the schedule, advances the policy
EMA inside the replays, round-trips a checkpoint, overlaps the collection with the updates and stops on its
wall-clock budget. Skipped without a CUDA device.

Ported from muscle-supermimic's ``tests/test_cuda_graph.py`` (github.com/kaibohex/muscle-supermimic @ 8a6244b,
Apache-2.0), on synthetic clips (``tests/conftest.py``).
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]

GRAPH = dict(cuda_graph=True, collect_graph=False, overlap_collect=False)


@pytest.fixture(scope="module", autouse=True)
def _triton_driver() -> None:
    from supermimic.train import warm_triton_driver

    warm_triton_driver()


def test_graphed_replays_the_captured_update() -> None:
    from torch import nn

    from supermimic.runner import Graphed, set_lr

    torch.manual_seed(0)
    dev = "cuda:0"
    x = torch.randn(64, 8, device=dev)
    nets = [nn.Linear(8, 4).to(dev) for _ in range(2)]
    nets[1].load_state_dict(nets[0].state_dict())
    opts = [
        torch.optim.Adam(
            n.parameters(),
            lr=torch.tensor(1e-2, device=dev),
            fused=True,
            capturable=True,
        )
        for n in nets
    ]

    def make_step(net: Any, opt: Any) -> Any:
        def step() -> tuple:
            opt.zero_grad(set_to_none=True)
            loss = (net(x) ** 2).mean()
            loss.backward()
            opt.step()
            return (loss.detach(),)

        return step

    eager, graphed = (
        make_step(nets[0], opts[0]),
        Graphed(make_step(nets[1], opts[1]), lambda: True),
    )
    for i in range(10):
        set_lr(opts[0], 1e-2 * (1 - 0.05 * i)), set_lr(opts[1], 1e-2 * (1 - 0.05 * i))
        (le,), (lg,) = eager(), graphed()
        assert abs(float(le) - float(lg)) < 1e-5
    assert graphed.graph is not None and graphed.calls == 10
    for p, q in zip(nets[0].parameters(), nets[1].parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)


def test_updates_run_as_cuda_graphs(clips: Path, tmp_path: Path) -> None:
    from tests.test_runner import _make

    _, runner = _make(
        str(clips / "clip0.npz"), device="cuda:0", pi_ema=0.9, wm_only_iters=0, **GRAPH
    )
    runner.log_dir = str(tmp_path)
    runner.learn(num_learning_iterations=6)
    g = runner.graphs
    assert g["wm"].graph is not None and g["policy"].graph is not None
    assert g["wm"].calls == 12 and g["policy"].calls == 5
    with open(tmp_path / "train_log.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6 and all(r["nonfinite"] == "0" for r in rows)
    for k in ("wm_loss", "pi_loss", "v_loss", "imag_rew", "pi_gradnorm"):
        assert all(abs(float(r[k])) < 1e6 for r in rows), k
    assert int(runner.pi_avg.n_averaged) == 6  # the EMA step ran inside the replays
    lr_v = runner.opt_v.param_groups[0]["lr"]
    assert torch.is_tensor(lr_v) and abs(float(lr_v) - runner.lr_at(5)) < 1e-9
    ck = tmp_path / "model_000006.pt"
    pi_before = copy.deepcopy(runner.pi.state_dict())
    runner.load(str(ck))
    assert runner.opt_v.param_groups[0]["lr"] is lr_v and runner.graphs is None
    runner.learn(num_learning_iterations=2)  # recaptures
    assert (
        runner.it == 8
        and int(runner.pi_avg.n_averaged) == 8
        and runner.graphs["policy"].calls == 2
    )
    assert any(
        not torch.equal(v, pi_before[k]) for k, v in runner.pi.state_dict().items()
    )


def test_the_recipe_collects_as_a_cuda_graph_concurrently(
    clips: Path, tmp_path: Path
) -> None:
    """The full recipe on a GPU: the collection step captured (episode ends and resets inside the graph) and
    overlapped with the update graphs, the host and device write heads together, and max_hours stopping training with
    a final checkpoint."""
    from tests.test_runner import _make

    def short(u: Any) -> None:
        u.cfg.episode_length_s = 0.3

    _, runner = _make(str(clips / "clips.txt"), device="cuda:0", num_envs=8, sampling="return", env_edit=short,
                      wm_only_iters=0, log_interval=2)  # fmt: skip
    c = runner.cfg
    assert c.cuda_graph and c.collect_graph and c.overlap_collect
    runner.log_dir = str(tmp_path)
    runner.learn(num_learning_iterations=12)
    col, buf = runner.collector, runner.buffer
    assert col.graph is not None and runner.graphs["policy"].graph is not None
    assert buf.ptr == int(buf.ptr_t) and runner.sim_steps == col.calls * 8
    with open(tmp_path / "train_log.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6 and all(r["nonfinite"] == "0" for r in rows)
    assert any(float(r["ep_len"]) > 0 for r in rows)
    assert float(runner.cmd.bin_G.abs().sum()) > 0
    runner.cfg.max_hours = 1e-9
    runner.learn(num_learning_iterations=100)
    assert runner.it == 13 and (tmp_path / "model_000013.pt").exists()


# Captured collector vs eager env on a GPU (job diagnostics): the body state differs by up to 2.6e-3 on plain v2 too
# (MuJoCo-Warp is not bitwise reproducible), the elastic fiber lengths by 3.5e-6 l_opt and the tendon forces by 6.7e-5
# Fmax; without the fiber reset of ended worlds by 1.24 l_opt and 21 Fmax. Bounds about 5x the measured gaps.
_GPU_FIBER_ATOL = {"fib": 2e-5, "ften": 3e-4}


def test_the_elastic_collection_step_is_captured_with_its_resets(body_clips: Any, tmp_path: Path) -> None:
    """The elastic body on a GPU: the captured collection step ends and resets the episodes of the eager env, with its
    actions, activations and fiber state (fibers of reset worlds at equilibrium)."""
    check_elastic_collection(body_clips, tmp_path)


def check_elastic_collection(body_clips: Any, tmp_path: Path) -> None:
    """:func:`test_the_elastic_collection_step_is_captured_with_its_resets`."""
    from tests.test_runner import collector_pair

    eager, graphed, _, n = collector_pair(body_clips, "myofullbody_v2_elastic", tmp_path, "cuda:0")
    be, bg = eager.buffer, graphed.buffer
    assert graphed.collector.graph is not None and graphed.collector.calls == n
    for key in ("done", "f", "ep_step"):
        assert torch.equal(be.data[key][:n], bg.data[key][:n]), key
    assert int(be.data["done"][:n].sum()) > 0
    for key in ("act", "a"):
        torch.testing.assert_close(bg.data[key][:n].float(), be.data[key][:n].float(), atol=1e-5, rtol=1e-5, msg=key)
    for key, atol in _GPU_FIBER_ATOL.items():
        gap = float((bg.data[key][:n] - be.data[key][:n]).abs().max())
        assert gap < atol, (key, gap)


def test_the_recipe_trains_the_elastic_body(body_clips: Any, tmp_path: Path) -> None:
    """The full recipe on the elastic body: the collection and both updates captured and overlapped, the fiber state
    in the buffer and the world model's input, a checkpoint that records it and loads."""
    from tests.test_runner import _make

    def short(u: Any) -> None:
        u.cfg.episode_length_s = 0.3

    body = "myofullbody_v2_elastic"
    _, runner = _make(str(body_clips(body) / "clips.txt"), device="cuda:0", num_envs=8, sampling="return",
                      env_edit=short, wm_only_iters=0, log_interval=2, body=body)  # fmt: skip
    runner.log_dir = str(tmp_path)
    runner.learn(num_learning_iterations=12)
    assert runner.collector.graph is not None and runner.graphs["policy"].graph is not None
    nf = runner.fiber.num
    assert runner.buffer.data["fib"].shape[-1] == nf and float(runner.buffer.data["fib"].abs().sum()) > 0
    assert runner.wm.in_norm.mean.shape[0] == runner.wm.in_dim
    with open(tmp_path / "train_log.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6 and all(r["nonfinite"] == "0" for r in rows)
    ck = torch.load(tmp_path / "model_000012.pt", map_location="cpu", weights_only=True)
    assert ck["contract"]["fibers"] == runner.fiber.names
    runner.load(str(tmp_path / "model_000012.pt"))


@pytest.mark.parametrize("body", ["myofullbody_v2_calibrated", "myofullbody_v2_elastic"])
def test_the_effort_preset_runs_in_the_graphs(body_clips: Any, body: str, tmp_path: Path) -> None:
    """The ``fullbody_v2`` preset on a GPU: the captured collection step scores the effort penalties like the eager env
    (the tracking terms' bounds of the CPU comparison), and the recipe captures both updates with them."""
    from tests.test_runner import _make, collector_pair

    eager, graphed, _, n = collector_pair(body_clips, body, tmp_path, "cuda:0", preset="fullbody_v2")
    assert graphed.collector.graph is not None and "effort_wasted_torque" in graphed.reward_names
    torch.testing.assert_close(graphed.buffer.data["r"][:n], eager.buffer.data["r"][:n], atol=2e-3, rtol=2e-2)

    def short(u: Any) -> None:
        u.cfg.episode_length_s = 0.3

    _, runner = _make(str(body_clips(body) / "clips.txt"), device="cuda:0", num_envs=8, sampling="return",
                      env_edit=short, wm_only_iters=0, log_interval=2, body=body, preset="fullbody_v2")  # fmt: skip
    runner.log_dir = str(tmp_path)
    runner.learn(num_learning_iterations=8)
    assert runner.collector.graph is not None and runner.graphs["policy"].graph is not None
    with open(tmp_path / "train_log.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 and all(r["nonfinite"] == "0" for r in rows)
    assert all(abs(float(r["imag_rew"])) < 1e6 for r in rows)
