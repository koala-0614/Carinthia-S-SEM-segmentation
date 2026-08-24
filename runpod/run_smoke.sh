#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_TYPE="${MODEL_TYPE:-vit_h}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs_runpod}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${ROOT_DIR}/checkpoints}"
validate_runpod_layout

case "${MODEL_TYPE}" in
  vit_h) CHECKPOINT_NAME="sam_vit_h_4b8939.pth" ;;
  vit_l) CHECKPOINT_NAME="sam_vit_l_0b3195.pth" ;;
  vit_b) CHECKPOINT_NAME="sam_vit_b_01ec64.pth" ;;
  *) echo "Unsupported MODEL_TYPE=${MODEL_TYPE}" >&2; exit 2 ;;
esac
CHECKPOINT_PATH="${CHECKPOINT_DIR}/${CHECKPOINT_NAME}"
HEATMAP_OUTPUT="${OUTPUT_ROOT}/smoke_heatmaps"
SAM_OUTPUT="${OUTPUT_ROOT}/smoke_sam_${MODEL_TYPE}"

"${PYTHON_BIN}" "${ROOT_DIR}/runpod/preflight.py" \
  --data-root "${DATA_ROOT}" --checkpoint "${CHECKPOINT_PATH}" --output-root "${OUTPUT_ROOT}"

echo "Generating five stratified heatmaps"
"${PYTHON_BIN}" "${ROOT_DIR}/heatmaps/normal_difference.py" \
  --data-root "${DATA_ROOT}" \
  --output-dir "${HEATMAP_OUTPUT}" \
  --samples-per-label 1

echo "Running SAM smoke test"
"${PYTHON_BIN}" "${ROOT_DIR}/sam_feedback/iterative_prompt_feedback.py" \
  --data-root "${DATA_ROOT}" \
  --heatmap-dir "${HEATMAP_OUTPUT}/raw" \
  --checkpoint "${CHECKPOINT_PATH}" \
  --model-type "${MODEL_TYPE}" \
  --device cuda \
  --output-dir "${SAM_OUTPUT}" \
  --max-images 5 \
  --artifacts all

echo "Smoke test complete: ${SAM_OUTPUT}/report.json"
