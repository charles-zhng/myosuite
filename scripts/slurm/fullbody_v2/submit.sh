#!/bin/bash
# Submit a fullbody_v2 Slurm script with the site settings from the environment.
#   scripts/slurm/fullbody_v2/submit.sh [sbatch options] <script> [script args]
# Sources $MYOSUITE_CLUSTER_ENV if set, picks the GPU or CPU account and partition
# (GPU if the script or an option requests --gres=gpu), writes the logs to
# $MYOSUITE_FULLBODY_V2_OUT/logs and exports the environment to the job. Leading
# sbatch options (--name=value form) are passed through; an explicit --account or
# --partition replaces the configured one. See README.md in this folder.
set -euo pipefail

if [[ -n ${MYOSUITE_CLUSTER_ENV:-} ]]; then
    # shellcheck source=/dev/null
    source "$MYOSUITE_CLUSTER_ENV"
fi

opts=()
while [[ $# -gt 0 && $1 == -* ]]; do
    opts+=("$1")
    shift
done
if [[ $# -eq 0 ]]; then
    echo "usage: $0 [sbatch options] <script> [script args]" >&2
    exit 2
fi
script=$1
shift
[[ -f $script ]] || script=$(dirname "$0")/$script
if [[ ! -f $script ]]; then
    echo "submit.sh: no such script: $1" >&2
    exit 2
fi

kind=CPU
grep -q '^#SBATCH --gres=gpu' "$script" && kind=GPU
own_account=0
own_partition=0
for o in "${opts[@]}"; do
    case $o in
        --gres=gpu* | --gpus*) kind=GPU ;;
        --account=*) own_account=1 ;;
        --partition=*) own_partition=1 ;;
    esac
done

# Variables the script requires with ${NAME:?...} (nested defaults excluded).
required=(MYOSUITE_FULLBODY_V2_OUT)
((own_account)) || required+=("MYOSUITE_SLURM_${kind}_ACCOUNT")
((own_partition)) || required+=("MYOSUITE_SLURM_${kind}_PARTITION")
mapfile -t from_script < <(grep -oE '(^|[^-])\$\{MYOSUITE_[A-Z0-9_]+:\?' "$script" |
    grep -oE 'MYOSUITE_[A-Z0-9_]+' | sort -u)
required+=("${from_script[@]}")
mapfile -t required < <(printf '%s\n' "${required[@]}" | sort -u)
missing=()
for v in "${required[@]}"; do
    [[ -n ${!v:-} ]] || missing+=("$v")
done
[[ -n ${MYOSUITE_VENV:-} || -n ${MYOSUITE_ROOT:-} ]] || missing+=("MYOSUITE_VENV or MYOSUITE_ROOT")
if ((${#missing[@]})); then
    printf 'submit.sh: unset: %s\n' "${missing[@]}" >&2
    echo "Set them or point MYOSUITE_CLUSTER_ENV at a file that does (see cluster.example.sh)." >&2
    exit 1
fi

args=()
if ((!own_account)); then
    account_var=MYOSUITE_SLURM_${kind}_ACCOUNT
    args+=("--account=${!account_var}")
fi
if ((!own_partition)); then
    partition_var=MYOSUITE_SLURM_${kind}_PARTITION
    partition=${!partition_var}
    if [[ $partition == *,* ]]; then
        echo "submit.sh: $partition_var must name one partition, got $partition" >&2
        exit 1
    fi
    args+=("--partition=$partition")
fi
logs=$MYOSUITE_FULLBODY_V2_OUT/logs
mkdir -p "$logs"
args+=("--output=$logs/%x_%j.out" "--error=$logs/%x_%j.err" --export=ALL --parsable)
export "${!MYOSUITE_@}"
job=$(sbatch "${args[@]}" "${opts[@]}" "$script" "$@")
echo "submitted $job ($kind) logs: $logs"
