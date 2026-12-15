#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="$PROJECT_ROOT/outputs/job_outputs"

mkdir -p "$OUTPUT_DIR" "$PROJECT_ROOT/outputs/models"

for gpu_count in 1 2 4; do
    memory_gb=$((16 * gpu_count))
    sbatch \
        --job-name="vit-b32-${gpu_count}gpu" \
        --partition=gpu \
        --nodes=1 \
        --ntasks="$gpu_count" \
        --cpus-per-task=8 \
        --mem="${memory_gb}G" \
        --gres="gpu:tesla:${gpu_count}" \
        --time=01:00:00 \
        --output="$OUTPUT_DIR/%x-%j.out" \
        "$SCRIPT_DIR/train_vit.sbatch" \
        "$gpu_count"
done
