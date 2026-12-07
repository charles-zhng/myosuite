# fullbody_v2 Slurm scripts

The job scripts in this folder read every site-specific setting from environment
variables. Submit them with `submit.sh`, which adds the account, partition and log
paths that `#SBATCH` lines cannot take from the environment.

## Variables

| Variable | Meaning |
|---|---|
| `MYOSUITE_ROOT` | Repository checkout. Used by `cpu_verification.sh` and `gpu_stack_smoke.sh`; the other scripts run in the directory they were submitted from. |
| `MYOSUITE_VENV` | Virtual environment to activate (default `$MYOSUITE_ROOT/.venv`). |
| `MYOSUITE_BIOMECH_REFS` | External reference data (OpenSim models, gait, strength and joint-load data); not distributed with the repository, see `myosuite/core/fullbody_v2/README.md`. |
| `MYOSUITE_FULLBODY_V2_OUT` | Scratch folder for job outputs, logs (`logs/`), the Warp kernel cache and pytest temporary files. |
| `MYOSUITE_SLURM_GPU_ACCOUNT`, `MYOSUITE_SLURM_GPU_PARTITION` | Account and single partition for scripts that request a GPU. |
| `MYOSUITE_SLURM_CPU_ACCOUNT`, `MYOSUITE_SLURM_CPU_PARTITION` | Account and single partition for CPU-only scripts. |

Copy `cluster.example.sh` to a path outside version control, fill it in and set
`MYOSUITE_CLUSTER_ENV` to it; `submit.sh` sources that file. Variables already in the
environment work too.

## Submitting

From the repository (or worktree) root:

```bash
export MYOSUITE_CLUSTER_ENV=/path/to/cluster.sh
scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/gpu_stack_smoke.sh
scripts/slurm/fullbody_v2/submit.sh --time=02:00:00 --partition=other_gpu \
    scripts/slurm/fullbody_v2/g8_hands_gpu.sh
MARK=mjlab scripts/slurm/fullbody_v2/submit.sh --gres=gpu:1 --cpus-per-task=8 \
    scripts/slurm/fullbody_v2/g8_verify.sh
```

- sbatch options go before the script, in `--name=value` form; arguments after the
  script go to the script. `--account=` or `--partition=` replaces the configured value.
- A script counts as a GPU job if it has an `#SBATCH --gres=gpu` line or you pass
  `--gres=gpu...` or `--gpus...`.
- Script variables (`MARK`, `STAGE`, `OUT`, ...) are passed by setting them in the
  environment: the job inherits it (`--export=ALL`).
- `submit.sh` refuses to submit while a required variable is unset. The scripts check
  the same variables, so a plain `sbatch` without them stops at once.

Several scripts and many of the tests they run need the reference data. Without
`MYOSUITE_BIOMECH_REFS` the tests look for a `biomech_refs` folder next to the
checkout (which a worktree does not have) and skip the tests that need it.
