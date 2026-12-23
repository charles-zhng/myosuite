#!/bin/bash
#SBATCH --job-name=fbv2_supermimic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
# SuperMimic (training/supermimic) on one (body, seed): train with the fast recipe on the
# body's fitted reference clips (every clip under $MYOSUITE_BIOMECH_REFS/clips whose fit
# metadata carries the body's kinematic fingerprint: Camargo walking and the KIT clips), then
# evaluate on the same clips: every checkpoint (training curve, eval.csv), the last one with
# and without test-time refinement, and the biomechanics report of the last one on a Camargo
# treadmill clip (CPU and mjlab). Submit from the repo (or worktree) root:
#   scripts/slurm/fullbody_v2/submit.sh [--time=HH:MM:SS] \
#       scripts/slurm/fullbody_v2/supermimic_train_eval.sh BODY SEED [HOURS] [PRESET]
# BODY: myofullbody_v2_native, myofullbody_v2, myofullbody_v2_calibrated,
# myofullbody_v2_elastic, myofullbody_v2_calibrated_elastic, myofullbody_v2_native_calibrated,
# myofullbody_v2_elastic_compliant, myofullbody_v2_wide, myofullbody_v2_wide_elastic
# myofullbody_v2_calf_elastic, myofullbody_v2_elastic_toe, myofullbody_v2_calf_calibrated
# or myofullbody_v2_rigid (see training/supermimic/README.md, "Bodies"). HOURS: training budget on the runner's clock,
# which starts after the env build and the first collection and includes the policy-update
# compilation (about 17 min with cold caches on a network filesystem; default 0.5).
# PRESET: the body's task default (fullbody_v2_activation_limit: activation and joint-limit
# torque penalties), supermimic (no penalties), fullbody_v2 (activation and co-contraction),
# fullbody_v2_activation (activation only), fullbody_v2_contact (fullbody_v2 plus the measured foot contacts) or fullbody_v2_metabolic (metabolic power and a small activation
# cost). Training noise goes through EXTRA_ARGS ("--env.motor-noise 1 --env.target-noise 1"). Raise --time to about HOURS + 1 h for the evaluation.
# SAVE_INTERVAL: iterations between checkpoints (default: the fast recipe's 250); every
# checkpoint is evaluated afterwards at 15-50 s each. REFINE: test-time-refinement steps for
# the last checkpoint's evaluation (default 5; 0 skips it, 16-31 min in the pilots).
# EXTRA_ARGS: further options of training/supermimic/scripts/train.py, word-split (e.g.
# "--agent.excitation-prior <file>").
# ITERATIONS: fixed training length, with the learning rate decaying over it (default: none,
# HOURS alone stops the run). Set HOURS high enough that the clock does not stop it first:
# 15000 iterations took 60-75 min including compilation.
# SUBJECT: a subject-body record (scripts/fullbody_v2/make_subject_body.py): train BODY scaled to
# that subject on the clips fitted to the scaled body (retarget_opensim_ik.py --subject). The
# biomechanics report then uses the subject's own clip: EVAL_CLIP, default
# <subject>_treadmill_speed125 (AB06_treadmill_speed125 without SUBJECT).
set -uo pipefail
BASE=${MYOSUITE_FULLBODY_V2_OUT:?see scripts/slurm/fullbody_v2/README.md}
REFS=${MYOSUITE_BIOMECH_REFS:?see scripts/slurm/fullbody_v2/README.md}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${MYOSUITE_VENV:-${MYOSUITE_ROOT:?set MYOSUITE_VENV or MYOSUITE_ROOT}/.venv}
BODY=${1:?usage: supermimic_train_eval.sh BODY SEED [HOURS] [PRESET]}
SEED=${2:?usage: supermimic_train_eval.sh BODY SEED [HOURS] [PRESET]}
HOURS=${3:-0.5}
PRESET=${4:-}
REFINE=${REFINE:-5}
SAVE_ARGS=(${SAVE_INTERVAL:+--agent.save-interval "$SAVE_INTERVAL"})
ITER_ARGS=(--agent.max-iterations "${ITERATIONS:-10000000}"
    ${ITERATIONS:+--agent.lr-decay-iters "$ITERATIONS"})
SUBJECT=${SUBJECT:-}
TAG=${SUBJECT:+_$(basename "$SUBJECT" .json)}
OUT=${OUT:-$BASE/supermimic/${BODY}${TAG}${PRESET:+_$PRESET}_s${SEED}_${SLURM_JOB_ID:-local}}
cd "$REPO"
source "$VENV/bin/activate" && command -v python >/dev/null || { echo "EXIT rc=1 cannot activate $VENV or find python"; exit 1; }
# a caller's PYTHONPATH may hold a copy of the packages on a faster file system
export PYTHONPATH=$REPO:$REPO/training/supermimic${PYTHONPATH:+:$PYTHONPATH} MUJOCO_GL=egl
export WARP_CACHE_PATH=$BASE/warp_cache
# per-run compile caches: concurrent jobs sharing one on a network filesystem fail with stale
# file handles
export TORCHINDUCTOR_CACHE_DIR=$OUT/inductor_cache
export TRITON_CACHE_DIR=$OUT/triton_cache
export TMPDIR=$OUT/tmp
mkdir -p "$OUT" "$TMPDIR"
echo "wall $(date +%s) start"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git log -1 --format='myosuite %H %s' | tee "$OUT/commit.txt"
git status --porcelain --untracked-files=no | tee -a "$OUT/commit.txt"
python -c "import myosuite, supermimic; print('myosuite at', myosuite.__file__, '| supermimic at', supermimic.__file__)"
echo "body $BODY subject ${SUBJECT:-none} seed $SEED hours $HOURS preset ${PRESET:-default} out $OUT"
SUBJ_ARGS=()
EVAL_DEFAULT=AB06_treadmill_speed125
if [[ -n $SUBJECT ]]; then
    SUBJ_ARGS=(--subject "$SUBJECT")
    cp "$SUBJECT" "$OUT/subject_body.json"
    CODE=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['subject'])" "$SUBJECT")
    EVAL_DEFAULT=${CODE}_treadmill_speed125
fi
EVAL_CLIP=${EVAL_CLIP:-$EVAL_DEFAULT}

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 30 \
    > "$OUT/gpu_mem.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

python training/supermimic/scripts/body_clips.py --body "$BODY" "${SUBJ_ARGS[@]}" \
    --root "$REFS/clips" --out "$OUT/clips.txt" | tee "$OUT/body.json" || exit 1
python -u training/supermimic/scripts/train.py --env.body "$BODY" ${SUBJECT:+--env.subject "$SUBJECT"} \
    ${PRESET:+--env.preset "$PRESET"} --env.motion-file "$OUT/clips.txt" --agent.seed "$SEED" \
    --agent.max-hours "$HOURS" "${ITER_ARGS[@]}" --agent.run-name "${BODY}${TAG}_s${SEED}" \
    "${SAVE_ARGS[@]}" ${EXTRA_ARGS:-} --log-root "$OUT" 2>&1 | tee "$OUT/train.log"
echo "wall $(date +%s) training done"
RUN=$(ls -d "$OUT"/supermimic_fullbody/*/ 2>/dev/null | tail -1)
LAST=$(ls "$RUN"model_*.pt 2>/dev/null | sort | tail -1)
if [[ -z $LAST ]]; then
    echo "EXIT rc=1 no checkpoint in $OUT"
    exit 1
fi
rc=0
echo "=== every checkpoint on the training clips -> ${RUN}eval.csv"
python -u training/supermimic/scripts/evaluate.py --run-dir "$RUN" \
    --motion-file "$OUT/clips.txt" --batch 8 2>&1 | tee "$OUT/eval_run.log" || rc=1
echo "=== last checkpoint $LAST"
python -u training/supermimic/scripts/evaluate.py --checkpoint "$LAST" \
    --motion-file "$OUT/clips.txt" --out "$OUT/eval_last.json" 2>&1 | tee "$OUT/eval_last.log" || rc=1
if ((REFINE > 0)); then
    python -u training/supermimic/scripts/evaluate.py --checkpoint "$LAST" \
        --motion-file "$OUT/clips.txt" --refine "$REFINE" --out "$OUT/eval_last_refine.json" \
        2>&1 | tee "$OUT/eval_last_refine.log" || rc=1
fi
CLIP=$(grep -m1 "camargo2021/.*/${EVAL_CLIP}.npz" "$OUT/clips.txt")
if [[ -n $CLIP ]]; then
    mapfile -t BARGS < <(python -c "import json, sys; print(*json.load(open(sys.argv[1]))['biomech_args'], sep='\n')" "$OUT/body.json")
    echo "=== biomechanics on $CLIP (${BARGS[*]})"
    python -u scripts/eval_fullbody_v2_biomech.py --policy "$LAST" \
        --policy-loader supermimic.deploy:biomech_policy "${BARGS[@]}" --clip "$CLIP" \
        --backend both --out "$OUT/biomech.json" > "$OUT/biomech.log" 2>&1 || rc=1
    tail -n 60 "$OUT/biomech.log"
else
    echo "no Camargo $EVAL_CLIP clip for $BODY: biomechanics evaluation skipped"
fi
echo "wall $(date +%s) evaluation done"
echo "EXIT rc=$rc out=$OUT run=$RUN"
exit $rc
