# Site settings for scripts/slurm/fullbody_v2. Copy outside the repository (or to a
# git-ignored path), fill in, and point MYOSUITE_CLUSTER_ENV at the copy.
export MYOSUITE_ROOT=/path/to/myosuite
export MYOSUITE_VENV=$MYOSUITE_ROOT/.venv
export MYOSUITE_BIOMECH_REFS=/path/to/biomech_refs
export MYOSUITE_FULLBODY_V2_OUT=/path/to/scratch/myofullbody_v2
export MYOSUITE_SLURM_GPU_ACCOUNT=my_gpu_account
export MYOSUITE_SLURM_GPU_PARTITION=my_gpu_partition
export MYOSUITE_SLURM_CPU_ACCOUNT=my_cpu_account
export MYOSUITE_SLURM_CPU_PARTITION=my_cpu_partition
