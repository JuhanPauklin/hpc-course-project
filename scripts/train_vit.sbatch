#!/usr/bin/env bash
# Resource counts are passed by submit_scaling.sh for each scaling run.
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8 \

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Slurm did not set SLURM_SUBMIT_DIR}"
GPU_COUNT="${1:?Usage: sbatch train_vit.sbatch <1|2|4>}"

case "$GPU_COUNT" in
    1|2|4) ;;
    *)
        echo "GPU count must be 1, 2, or 4; got: $GPU_COUNT" >&2
        exit 2
        ;;
esac

if [[ "${SLURM_NTASKS:-}" != "$GPU_COUNT" ]]; then
    echo "Expected SLURM_NTASKS=$GPU_COUNT, got ${SLURM_NTASKS:-unset}" >&2
    exit 2
fi

cd "$PROJECT_ROOT"
echo "Project directory: $PROJECT_ROOT"
echo "Running as: $(id -un) (uid $(id -u))"
mkdir -p outputs/job_outputs outputs/models

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "Job: ${SLURM_JOB_ID:-unknown}"
echo "GPUs/tasks: $GPU_COUNT"
echo "CPUs per task: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Node list: ${SLURM_JOB_NODELIST:-unknown}"

srun \
    --ntasks="$GPU_COUNT" \
    --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
    ./projectenv/bin/python src/train_model.py \
    --epochs "${EPOCHS:-10}" \
    --global-batch-size "${GLOBAL_BATCH_SIZE:-64}" \
    --workers "${DATALOADER_WORKERS:-4}"
