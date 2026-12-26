#!/bin/bash
# Run from an activated Python environment.
set -euo pipefail
# Usage: ./evaluate.sh <CHECKPOINT_NAME>

if [ -z "${1:-}" ]; then
  echo "Error: Checkpoint name is required."
  echo "Usage: ./evaluate.sh <CHECKPOINT_NAME>"
  exit 1
fi

CHECKPOINT_NAME=$1
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/${CHECKPOINT_NAME}"

echo "======================================"
echo "📊 Evaluation Started"
echo "📂 Target outputs dir: ${OUTPUT_DIR}"
echo "======================================"

cd "${PROJECT_ROOT}"

python evaluate.py \
    --results_root "${OUTPUT_DIR}" \
    --normalization True
