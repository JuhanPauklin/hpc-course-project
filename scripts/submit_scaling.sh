#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="$PROJECT_ROOT/outputs/job_outputs"

mkdir -p "$OUTPUT_DIR" "$PROJECT_ROOT/outputs/models"
cd "$PROJECT_ROOT"

for gpu_count in 1 2 4; do
    memory_gb=$((16 * gpu_count))
    sbatch \
        --job-name="vit-b32-${gpu_count}gpu" \
        --ntasks="$gpu_count" \
        --mem="${memory_gb}G" \
        --gres="gpu:tesla:${gpu_count}" \
        --output="$OUTPUT_DIR/%x-%j.out" \
        "$SCRIPT_DIR/train_vit.sbatch" \
        "$gpu_count"
done
