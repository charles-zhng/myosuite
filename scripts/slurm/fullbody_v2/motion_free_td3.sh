#!/bin/bash
#SBATCH --job-name=fbv2_motion_free
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
# TD3 (training/td3) on walking without motion data (preset fullbody_v2_motion_free).
# Submit from the repo (or worktree) root:
#   scripts/slurm/fullbody_v2/submit.sh scripts/slurm/fullbody_v2/motion_free_td3.sh \
#       RUN_DIR NUM_ENVS SEED [trainer options, e.g. --td3.max-hours 2]
# BODY_JSON holds FullbodyV2SpecConfig fields (default: midfoot joint and heel pad; {} is
# the default body); PRESET=fullbody_v2_motion_free_metabolic charges metabolic power.
# The same command resumes RUN_DIR, also after a preemption (the job is requeued). Lost
# then: the work since the last checkpoint (10 min) and the replay buffer, which is
# refilled with the current policy before the next update (--td3.save-buffer keeps it).
set -uo pipefail
RUN=${1:?RUN_DIR} NUM_ENVS=${2:?NUM_ENVS} SEED=${3:?SEED}
shift 3
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV"; exit 1; }
CACHE=$BASE/tmp/motion_free_${SLURM_JOB_ID:-local}
# A caller's PYTHONPATH may hold a copy of the packages on a faster file system; with
# PYTHON="python -S" the environment's own site-packages are then left out.
export PYTHONPATH=$REPO:$REPO/training/td3${PYTHONPATH:+:$PYTHONPATH}
export MUJOCO_GL=egl TMPDIR=$CACHE/tmp
export WARP_CACHE_PATH=$CACHE/warp TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
mkdir -p "$RUN" "$TMPDIR" "$WARP_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR"
BODY_JSON=${BODY_JSON:-'{"enable_midfoot": true, "enable_heel_pad": true}'}
PRESET=${PRESET:-fullbody_v2_motion_free}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== START $(date '+%F %T') $(git log -1 --format=%h) $RUN n=$NUM_ENVS seed=$SEED $*"
# gamma: the 3.3 s horizon of 0.99 at Wang et al.'s 30 Hz, at 50 Hz. The largest step
# reward, 0.22, over 1 - gamma is 36.7; v_min keeps their -1/3 of v_max.
# init-action: every muscle starts at excitation 0.1. At their 0.5 this body pushes into its
# joint limits (381 N m on average), so each step costs reward and an early fall pays.
${PYTHON:-python} -u -m myosuite_td3.train myoFullBodyDirectionalV2-v0 --out "$RUN" \
    --num-envs "$NUM_ENVS" --ctrl-dt 0.02 \
    --task-kwargs "{\"preset\": \"$PRESET\", \"body\": $BODY_JSON}" \
    --td3.gamma 0.994 --td3.v-min -12 --td3.v-max 37 --td3.init-action -0.8 --td3.seed "$SEED" "$@" &
PID=$!
trap 'kill -USR1 $PID' USR1 TERM
wait $PID
rc=$?
# a trapped signal ends the first wait; the trainer then writes its checkpoint
while kill -0 $PID 2>/dev/null; do
    wait $PID
    rc=$?
done
rm -rf "$CACHE"
echo "EXIT rc=$rc $(date '+%F %T')"
exit $rc
