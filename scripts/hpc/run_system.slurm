#!/bin/bash
#SBATCH --job-name=sr-system
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
: "${SR_AGENT_SIF:?Set the shared path of a compatible Apptainer .sif image}"
[[ "$SR_AGENT_SIF" == /mnt/* && -r "$SR_AGENT_SIF" ]] || {
    echo 'SR_AGENT_SIF must be a readable shared /mnt path' >&2; exit 2;
}

shared_home=/mnt/a10/lixh26
project=${SR_AGENT_PROJECT:-/home/lixh26/agent/SR-agent}
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export SLURM_EXPORT_ENV=ALL
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_SLURM_JOB_GPUS="${SLURM_JOB_GPUS:?Missing allocated GPU identifiers}"
export APPTAINERENV_PATH="/home/lixh26/miniconda3/envs/agent/bin:/usr/local/bin:/usr/bin:/bin"
export APPTAINERENV_CONDA_DEFAULT_ENV=agent
export APPTAINERENV_CONDA_PREFIX=/home/lixh26/miniconda3/envs/agent
# Slurm sets CUDA_VISIBLE_DEVICES. Do not select a physical GPU yourself.
exec srun /usr/bin/apptainer exec --nv \
    --bind /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro \
    --bind "$shared_home:/home/lixh26" \
    --pwd "$project" \
    "$SR_AGENT_SIF" \
    /home/lixh26/miniconda3/envs/agent/bin/python -u scripts/hpc/run_system.py
