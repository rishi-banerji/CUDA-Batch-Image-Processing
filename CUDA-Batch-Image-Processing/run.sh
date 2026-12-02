
#!/usr/bin/env bash

set -euo pipefail

COUNT="${1:-500}"
OPERATION="${2:-all}"

mkdir -p artifacts
mkdir -p output

echo "Collecting GPU information..."

nvidia-smi > artifacts/gpu_info.txt
nvcc --version >> artifacts/gpu_info.txt

echo "Compiling CUDA program..."

make

echo "Running image processing..."

./image_processor \
    --input dataset \
    --output output \
    --operation "$OPERATION" \
    --count "$COUNT" \
    --brightness 50 \
    2>&1 | tee artifacts/execution_log.txt

echo "Execution completed successfully."
