# TD3 for MyoSuite tasks

Off-policy training of registered MyoSuite tasks on mjlab: TD3 with many parallel envs, large
batches and a distributional twin critic.

## Attribution

The method is FastTD3 (Seo et al. 2025, *FastTD3: Simple, Fast, and Capable Reinforcement Learning
for Humanoid Control*, [code](https://github.com/younggyoseo/FastTD3), MIT), built on TD3
(Fujimoto et al. 2018). The defaults are the settings of Wang et al. 2026
([arXiv:2609.11083](https://arxiv.org/abs/2609.11083)), who trained a 136-muscle runner with it.

| File | Source |
|---|---|
| `networks.py`, `agent.py`, `config.py` | adapted from FastTD3 (MIT) as distributed with [msk_envs](https://github.com/willwng/msk_envs) (Apache-2.0, commit `0832c5c4`, `msk_envs/train`); each file says so in its header, notices in `LICENSE-FastTD3.txt`, Apache licence in `LICENSE` |
| `buffer.py`, `runner.py`, `env.py`, `deploy.py`, `train.py` | new |

Differences from FastTD3: each observation is stored once and in half precision; a transition
that ends in a time-out is left out of the critic's loss instead of storing its last observation;
exploration noise is clipped to the action range before it is stored; the observation statistics
come from the collected observations only; updates per step follow from the number of envs; the
twin networks, the value projection and the running statistics are rewritten more compactly;
the action of the untrained policy can be set (`init_action`).

## Updates and the number of envs

`transitions_per_update` (512) and `batch_size` (8192) are fixed. More envs give more updates per
vectorised step and leave the reuse of each transition (`replay_ratio`, 16) unchanged. This is a
choice, not a published result: Beukman et al. 2026
([arXiv:2603.06009](https://arxiv.org/abs/2603.06009)) studied the question for PPO.

Each log line gives `sim_fraction` (share of the time spent simulating), `updates_per_s`,
`actor_grad_norm`, `critic_grad_norm` and `policy_shift_rms`, the change of the policy's actions on
fixed observations since the last line. If the return is flat while the last three stay large, resume
with a smaller `--td3.actor-lr` in a copy of the run directory.

## Use

```bash
python -m myosuite_td3.train ENV_ID --out DIR --num-envs 4096 --td3.v-min -5 --td3.v-max 15
```

Set `v_min` and `v_max` to cover the task's discounted returns: at most the largest step reward
over `1 - gamma`.

Run the same command again to resume. `latest.pt` holds the networks, target, optimisers,
observation statistics and counters. The envs start new episodes. The replay buffer is kept only with
`--td3.save-buffer`; otherwise it is lost and `refill_steps` vectorised steps are collected with the
current policy before the next update.

`myosuite_td3.deploy.load_policy` returns a checkpoint's policy.

## Status

Tested on a toy problem (`tests/`). The comparison with PPO on the four benchmark tasks of
`docs/source/developer/training-guidelines.md` has not been run.
