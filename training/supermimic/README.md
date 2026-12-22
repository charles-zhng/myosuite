# myoSuperMimic (experimental)

SuperMimic ([Liao et al., arXiv:2610.28480](https://arxiv.org/abs/2610.28480)) for MyoSuite's multi-clip full-body
tracking task `myoMimic-v0`: a learned world model for the body mechanics, with the muscle activation dynamics and the
task's observation, reward and failure rule computed analytically, and a policy trained by backpropagating through
imagined rollouts.

This is a self-contained training project (`training/supermimic/`, import name `supermimic`), not part of the
installable `myosuite` package; see `docs/source/developer/training-guidelines.md`. MyoSuite never imports it.

## Attribution and licences

myoSuperMimic is a port, not an original MyoSuite method.

| Source | Licence | What this project takes from it |
|---|---|---|
| SuperMimic, [Liao et al., arXiv:2610.28480](https://arxiv.org/abs/2610.28480) | paper | the method: world model, analytic heads, policy learning through imagined rollouts, test-time refinement |
| [muscle-supermimic](https://github.com/kaibohex/muscle-supermimic) @ `8a6244b` | Apache-2.0 | most of `supermimic/` (runner, world model, replay, optimizers, collection, evaluation, refinement, kinematics, muscle geometry, activation dynamics, mirror augmentation) and `scripts/bench.py`; notice in `NOTICE-muscle-supermimic.txt`, licence in `LICENSE` |
| [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (Chong Zhang, ETH Zurich) | MIT | the SuperMimic runner, networks and buffer muscle-supermimic ported; `LICENSE-supermimic_vibed.txt` |
| [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) and [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) | MIT | the fast-recipe pieces muscle-supermimic ported (policy EMA, no-sync update loop, Muon split, policy learning-rate schedule, reset-statistics fixes); `LICENSE-BlinkMimic-InstantTrack.txt` |
| [XMimic](https://github.com/Sentient-X/xmimic) | MIT | ideas, reimplemented here: the systems options `kin_unbind`, `hoist_goal`, `muon_batched`, `gc_freeze` |
| [MuscleMimic](https://github.com/amathislab/musclemimic) | — | the task's MDP and its KIT train/test split (in MyoSuite's task, not here) |

`LICENSE-SuperMimic-Reproduced.txt` keeps the notice of [SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced), the reproduction MyoSuite's first SuperMimic adaptation used.
Every ported file says so in its header (`Copyright 2026 The muscle-supermimic Authors. Modified for MyoSuite`) and
names its upstream file in its docstring.

New MyoSuite code (header `Copyright (c) MyoSuite Authors`): `supermimic/env.py` (the task through `make_env`),
`supermimic/train.py`, `supermimic/finetune.py`, `scripts/train.py`, `scripts/evaluate.py`, `scripts/finetune.py`, the
tests not marked as ported, and in the ported files the changes for MyoSuite's task: the task's pure term functions
evaluated on imagined states, myo_sim's body and its joint couplings, the action map and the checkpoint layout.

## What lives where

| | |
|---|---|
| MyoSuite task (`myosuite/envs/myo/tasks/mimic/tracking/`, twin in `backends/mjlab/tasks/mimic_tracking/`) | motion library, reset sampling, presets, metrics; its observation / reward / failure terms are pure functions in `myosuite/terms/mimic_track.py` |
| this project (`supermimic/`) | differentiable kinematics, muscle geometry and activation dynamics (`kinematics.py`, `muscle_geometry.py`, `activation.py`), the task's terms on its states (`heads.py`, `task.py`), mirror augmentation, world model, replay buffer, optimizers, collection, runner, evaluation, refinement, fine-tuning |

Each term of the task's env cfg carries its pure function (`func.pure`). The runner builds the task's `TrackState`
from a body state with its own kinematics and calls those functions, so the simulator and the imagination score
transitions with the same code. The env observes MuJoCo's state, the method its projection onto the joint couplings
(they differ by the couplings' constraint violation, about a millimetre).

## Install

```bash
pip install "myosuite[mjlab]"   # or: pip install -e ".[mjlab]" from a MyoSuite checkout
pip install "git+https://github.com/MyoHub/myosuite.git@v3.1.0#subdirectory=training/supermimic"
# or, from a checkout: pip install -e training/supermimic
```

This version needs MuJoCo-Warp 4.1 (`mujoco-warp>=4.1,<4.2`): the muscle geometry follows MuJoCo 4.1's side-site
wrap rule and the collector reads MuJoCo-Warp 4.1's overflow flags. That contradicts MyoSuite's `mjlab` extra, which
still requires `mujoco-warp<4`, so `pip install` cannot resolve both as published; install MuJoCo / MuJoCo-Warp 4.1
and an mjlab that runs on them explicitly. It was run on MuJoCo and MuJoCo-Warp 4.1.0, warp 1.20, torch 2.14.1 and
mjlab 1.6.0 with local changes for MuJoCo 4.1 (the `discrete` integrator, Warp callbacks, rotations read from
`xquat`). MuJoCo-Warp 3.11, the stack of the results below, is untested since these changes.

The project needs the `myosuite` it was written against (`myoMimic-v0` and its pure terms); install both from the
same branch. Use a separate virtual environment if another training project needs other torch / mjlab versions.

The task reads the AMASS KIT motions retargeted onto the task model from a local cache, which
`scripts/mimic/retarget_amass.py` (in MyoSuite) fills from an AMASS download; `MYOSUITE_KIT_ROOT` points at another
folder of retargeted clips.

## The env

`supermimic.env.make_task_env(TaskEnvCfg(...), device, seed)` builds the task with
`make_env(EnvConfig("myoMimic-v0", ctrl_dt=..., task_kwargs={"preset": "supermimic", "overrides": {...}}), backend="mjlab")`.
`TaskEnvCfg`'s defaults are the task's `supermimic` preset (the registered default): 50 Hz control, no muscle
observations, return-based resets with the reset-statistics fix and 30 % of the resets before recent failure points.

## Bodies

`TaskEnvCfg.body` (`--env.body`) selects the body; the checkpoint's task contract records it (name, body-config hash,
kinematic fingerprint), so loading refuses a checkpoint of another body. A non-default v2 body's model name is
`myofullbody_v2@<hash>`, the hash of the config fields that differ from the defaults, so a new option with a default
value renames no body.

On 2026-12-13 the default v2 became the body trained before as `myofullbody_v2_calf_elastic_toe` (that name is
removed), and the earlier default is `myofullbody_v2_rigid`. The other names build the same bodies as before, but
their hashes changed. Old names and hashes are not translated, so a checkpoint written before then is refused and
loads only with `accept_contract_mismatch`.

| `body` | task | |
|---|---|---|
| `myofullbody` (default) | `myoMimic-v0` | myo_sim's MyoFullBody; the KIT benchmark |
| `myofullbody_v2_native` | `myoMimicFullbodyV2-v0` | v2 with every pass off (`FullbodyV2SpecConfig.all_passes_off`) |
| `myofullbody_v2` | `myoMimicFullbodyV2-v0` | v2 defaults (`FullbodyV2SpecConfig()`): elastic leg muscles, the `ref_male_pcsa` variant, the measured toe range and the windlass pulley, and the 20 anatomy fixes (since 2026-12-16 also the measured trunk mass, intervertebral curves, thoracic transversospinalis, toe axis and shoulder fibre lengths; 390 actuators) |
| `myofullbody_v2_rigid` | `myoMimicFullbodyV2-v0` | the v2 default before 2026-12-13 (`FullbodyV2SpecConfig.rigid()`): rigid tendons, no strength variant, myo_sim's toe range, no pulley; the base of the bodies below |
| `myofullbody_v2_calibrated` | `myoMimicFullbodyV2-v0` | rigid v2 with the `ref_male_rigid` strength variant |
| `myofullbody_v2_elastic` | `myoMimicFullbodyV2-v0` | rigid v2 with elastic-tendon leg muscles (below) |
| `myofullbody_v2_calibrated_elastic` | `myoMimicFullbodyV2-v0` | rigid v2 with elastic leg muscles and the `ref_male_elastic` strength variant |
| `myofullbody_v2_native_calibrated` | `myoMimicFullbodyV2-v0` | every pass off, with the `ref_male_native_rigid` strength variant (fitted to the unmodified muscles) |
| `myofullbody_v2_elastic_compliant` | `myoMimicFullbodyV2-v0` | `myofullbody_v2_elastic` with the `COMPLIANT_TRICEPS_SURAE` tendons (gastrocnemii and soleus tendon strain 0.10 at peak force instead of 0.049) |
| `myofullbody_v2_wide` | `myoMimicFullbodyV2-v0` | rigid v2 with the `ref_male_wide_rigid` variant: leg strength, tendon slack and shortening speed refitted to joint-moment data |
| `myofullbody_v2_wide_elastic` | `myoMimicFullbodyV2-v0` | rigid v2 with elastic leg muscles and the `ref_male_wide_elastic` variant (also shifts the passive fiber curve) |
| `myofullbody_v2_calf_elastic` | `myoMimicFullbodyV2-v0` | `myofullbody_v2_wide_elastic` with the `ref_male_calf_elastic` variant: soleus and gastrocnemius peak forces refitted so plantarflexion strength matches measurements with the knee extended and flexed |
| `myofullbody_v2_elastic_toe` | `myoMimicFullbodyV2-v0` | `myofullbody_v2_elastic` with the measured toe dorsiflexion limit (`fix_toe_range`, -72 deg instead of -30 deg) and the plantar-fascia windlass pulley (`fix_windlass_pulley`); needs clips fitted to its toe range |
| `myofullbody_v2_calf_calibrated` | `myoMimicFullbodyV2-v0` | the default anatomy (all 20 anatomy fixes) with the `ref_male_calf_elastic` variant instead of `ref_male_pcsa`; same kinematic fingerprint as `myofullbody_v2`, so it trains on the same clips |
| `myofullbody_v2_midfoot` | `myoMimicFullbodyV2-v0` | the default v2 with the midfoot (Chopart) joint (`enable_midfoot`): the arch bends under load and the forefoot is its own body (6 touch values instead of 4); needs clips fitted to it |
| `myofullbody_v2_midfoot_heel_pad` | `myoMimicFullbodyV2-v0` | `myofullbody_v2_midfoot` with the heel pad (`enable_heel_pad`): the calcaneal sole capsules compress like the measured heel pad; contact parameters only, so it trains on the midfoot body's clips and subject records |

There is no rigid calf body: with a rigid tendon, no choice of soleus and gastrocnemius strength and tendon
slack meets the measured plantarflexion strength at both knee angles while keeping the fibres above 0.5 optimal
lengths over the ankle and knee range (`myosuite/tests/test_fullbody_v2_calf_strength.py`).

The v2 bodies have no default clips: pass `--env.motion-file`, e.g. the list `scripts/body_clips.py` writes of the
clips fitted to a body (their refit metadata carries the body's kinematic fingerprint). Strength and tendons do not
change the skeleton, so the calibrated, wide, calf, elastic and compliant bodies use `myofullbody_v2_rigid`'s clips
and `myofullbody_v2_native_calibrated` uses `myofullbody_v2_native`'s; the toe range does, so the default
`myofullbody_v2` and `myofullbody_v2_elastic_toe` need clips fitted to it. `evaluate.py` needs `--motion-file` for a
v2 checkpoint. Under `$MYOSUITE_BIOMECH_REFS/clips` each v2 body with the rigid default's or the native skeleton
resolves 24 clips (8 Camargo walking, 16 KIT); none fits the default's toe range. The speed-sweep and the earlier, uncorrected clips are kept in `clips_speed_sweep/` and `clips_uncorrected/`,
outside that root (see `myosuite/core/fullbody_v2/README.md`).

The elastic body's compliant-tendon muscles (46 of its 80 elastic leg muscles) carry a fiber length as a second
activation state. It is part of the method's state: the collector stores it with the tendon force, the world model
takes both as input, and imagination advances it with `supermimic.fiber.FiberDynamics`, the simulator's
backward-Euler fiber dynamics in torch (one substep per physics step and three Newton iterations instead of eight
substeps; gradients by the implicit function theorem). The heads read every elastic muscle's force from the fiber
state. Worlds reset in the graphed collector start with fibers at equilibrium, like the env's reset event. The
analytic step was chosen over a learned one because it matches the simulator to a median 2e-4 optimal fiber lengths
and 1e-3 of the maximum isometric force per control step (`tests/test_fiber.py`), while holding the fiber or
assuming static equilibrium misses the tendon force by a median 3-6 % and up to 110 %. The checkpoint's task
contract lists the fiber muscles.

`tests/test_kinematics.py` checks the kinematics (couplings included), muscle lengths and velocities against MuJoCo
on every body; `tests/test_runner.py` checks the analytic terms against the env and the collector against
`env.step` on every trainable body.

## Presets

`TaskEnvCfg.preset` (`--env.preset`) selects the task's preset: `supermimic` (default; the tracking reward) or
`fullbody_v2`, which adds the task's effort penalties (`EffortCfg`): the mean squared muscle activation and the wasted
(co-contracted) muscle torque per body mass of `myosuite.terms.cocontraction`, on the hips, knees and ankles. The
method differentiates both through imagination (`supermimic/effort.py`), with the env cfg's weights: the activation
of the state; moment arms as the rates of the muscle lengths under unit velocities of the scored joints
(`MuscleGeometry.length_velocities`, coupled joints included, like MuJoCo's `actuator_moment` the env reads); forces
from the muscle force law on the state, an elastic body's from its fiber state. Every body supports it.
`tests/test_effort.py` checks both terms and the total reward against the env on simulated transitions (wasted torque
within 1e-4 relative on the rigid-tendon bodies but `myofullbody_v2_native`, 1.2e-2 there, 3.4e-3 on the elastic
one). Under `fullbody_v2` the evaluation's normalized return includes the penalties. `fullbody_v2_activation` is
`fullbody_v2` with the wasted-torque weight at 0 (the activation penalty only), an ablation of the co-contraction
penalty with the same observations, actions and failure rule. `fullbody_v2_activation_limit` also charges the torque
that joint limits carry (`EffortCfg.limit_torque`, `myosuite.terms.joint_limits`); the world model predicts this cost
as one more output next to the foot touch (`tests/test_limit_torque.py`), because the limits are too stiff to compute
it from predicted joint angles. `fullbody_v2_contact` is `fullbody_v2` plus the
task's `contact` reward component: each foot loaded when the clip's measured gait events (the Camargo clips' belt
force) put it in stance and unloaded in its swing; the method scores it on the world model's touch forces
(`tests/test_contact.py`). Clips without events (KIT) score it 1. `fullbody_v2_metabolic` charges the muscles'
Umberger (2010) metabolic power per body mass (`myosuite.terms.metabolic_effort`) and a small mean squared
activation, without the wasted torque; the method evaluates the power on its states (muscle geometry, activations,
an elastic body's fiber lengths) and the excitations applied in the step (`EffortCfg.metabolic`, `--env.metabolic`
sets its weight; `tests/test_energy_noise.py`). `--env.muscle-mass measured_volume` charges the muscle masses of
measured volumes and cross-sections (`EnergyModelCfg.muscle_mass`) instead of peak force over one specific tension, in
the env's reward term, the method's term and evaluation (the checkpoint records it).

Two training-only noises are opt-in and off in evaluation. `--env.motor-noise K` adds signal-dependent motor noise of
K times the size matched to isometric force variability (`MotorNoiseCfg.isometric_force_cv()`: a multiplicative
factor on every muscle's excitation, an Ornstein-Uhlenbeck process at the control step). The task applies it in the
env; the method applies the same noise where it steps the muscles itself: after exploration in the graphed
collection, and in imagination before the activation dynamics, reparameterised so the policy gradient passes
through it. The buffer keeps the action (which the observation's action history reads) and the applied excitation
(which the world model learns from) apart. `--env.target-noise K` trains on `--env.target-copies` perturbed copies of
every clip (smooth joint and root drift of K times the motion-capture error size, `TargetNoiseCfg.motion_capture()`);
the heads, resets and imagination read the env's perturbed library. `scripts/evaluate.py --motor-noise K` evaluates
with motor noise; the clips are always clean there.

## Train, evaluate, refine, fine-tune

```bash
# the benchmark: the fast recipe (fast_runner_cfg + TaskEnvCfg defaults) on myoMimic-v0's default clips, MuscleMimic's
# 972 KIT training motions; evaluate.py scores on the 108 held-out ones (supermimic/data/kit_test.txt) by default.
# Any --agent.* / --env.* field can be overridden.
python training/supermimic/scripts/train.py --agent.max-hours 0.5 --agent.seed 1
# held-out evaluation of every checkpoint of a run (eval.csv: normalized return, failed clips, MPJPE, joint errors)
python training/supermimic/scripts/evaluate.py --run-dir logs/rsl_rl/supermimic_fullbody/<run> --batch 8
# one checkpoint, with test-time action refinement through the world model (5 gradient steps per control step)
python training/supermimic/scripts/evaluate.py --checkpoint <run>/model_004000.pt --refine 5
# fine-tune a baseline on a few clips (a clip, a directory or a .txt list), evaluated on them before and after
python training/supermimic/scripts/finetune.py --checkpoint <run>/model_008000.pt --motion-file my_clips.txt \
    --iterations 2000 --out logs/ft_my_clips
# seconds per iteration, piece by piece
python training/supermimic/scripts/bench.py
```

The recipe: CUDA-graphed world-model and policy updates and graphed collection on a second stream, no host syncs,
50 Hz control, horizon 16, a semi-implicit world model with mirror augmentation, a 200-iteration world-model warm-up,
Beta exploration noise, Muon, policy EMA 0.995. The XMimic systems options give the same updates up to floating-point
rounding and take about 11 % less time per iteration on one RTX 5090: `kin_unbind` and `gc_freeze` are on by default,
`hoist_goal` and `muon_batched` in the fast recipe. On a CPU the graph options turn off. Not ported: MS-Human-700, DEP
exploration, evaluation-guided resets, BlinkMimic's probe graph.

Checkpoints (`model_*.pt`) hold the deployed (averaged) policy, the live policy, world model, critic, all normalizers,
optimizer states, the action map and the env settings they were trained with, so evaluation and fine-tuning match the
control rate and observation without flags. They also store the resolved task contract (every observation term in
order with its width, the actuators, the model and its version, the timing), and loading refuses a checkpoint trained
on another contract; set `accept_contract_mismatch` for an intentional transfer.

The graphed collector writes `ctrl`, `qpos`, `qvel` and `act` of the MuJoCo-Warp data and calls MuJoCo-Warp's `step`,
`forward` and masked `reset_data` itself, so that one collection step, resets included, is captured as one CUDA graph
(the manager env's step and reset cannot be). `tests/test_runner.py` checks it against `env.step` + `env.reset(ids)`.

## Results

Speed against muscle-supermimic on MuscleMimic's MyoFullBody (`musclemimic_models`), measured on 2026-11-08 with the
first version of this port (MyoSuite PR #634) before it moved to myo_sim's body. One RTX 5090 per stack and the same
package versions (torch 2.14.1, triton 3.8.0, mjlab 1.6.0, MuJoCo / MuJoCo-Warp 3.11, warp 1.18); the recipe without
muscle observations, 1024 environments, a 30-minute training budget, every 250-iteration checkpoint evaluated on the
108 held-out KIT clips. One seed per row (cold: seed 0, warm: seed 1), so differences of a minute or so are within
run-to-run noise.

| | muscle-supermimic @ 8a6244b | this port |
|---|---:|---:|
| seconds per iteration (training, median) | 0.130 | 0.128 |
| iterations in 30 min (warm compile caches) | 13883 | 13993 |
| compilation before the first policy update (cold caches) | 5.1 min | 5.1 min |
| first held-out normalized return >= 0.83, warm caches | 9.8 min | 10.8 min |
| first held-out normalized return >= 0.83, cold caches | 14.8 min | 15.8 min |
| all 108 held-out clips tracked to the end first, warm caches | 12.5 min | 16.7 min |
| after 30 min, warm caches: return / failed clips / MPJPE | 0.923 / 0 / 25.0 mm | 0.922 / 3 / 23.0 mm |

Test-time refinement (`evaluate.py --refine 5`) of the warm run's last checkpoint raised the held-out return from 0.922
to 0.950 (upstream: 0.923 to 0.946) and lowered the MPJPE from 23.0 to 18.6 mm (upstream: 25.0 to 19.9 mm), with no
failed clip. One fine-tuning example (`finetune.py`, 6 minutes including about 5 minutes of compilation) used that
checkpoint on the held-out clip it tracked worst (KIT 348 `turn_right02`): the return on that clip went from 0.47 to
0.93 and the MPJPE from 46 to 23 mm.

## Planned: DynSyn action groups

The policy acts through an action map from its outputs to the muscle excitations: identity today, so checkpoints hold
one output per muscle. DynSyn muscle groups ([He et al., ICML 2024](https://arxiv.org/abs/2407.11472)) would replace it
with one output per group; the checkpoint layout already records the map, so adding groups needs no new format. Not
implemented yet.

## Tests

```bash
cd training/supermimic && pytest    # the CUDA-graph tests skip without a GPU
```

The tests run on synthetic clips (`tests/conftest.py`), so they need no AMASS data. MyoSuite's CI does not run them.
