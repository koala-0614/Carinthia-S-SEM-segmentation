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
HEATMAP_OUTPUT="${OUTPUT_ROOT}/difference_all"
SAM_OUTPUT="${OUTPUT_ROOT}/sam_${MODEL_TYPE}_all"

"${PYTHON_BIN}" "${ROOT_DIR}/runpod/preflight.py" \
  --data-root "${DATA_ROOT}" --checkpoint "${CHECKPOINT_PATH}" --output-root "${OUTPUT_ROOT}"

echo "[1/2] Generating all defect heatmaps"
HEATMAP_COUNT=0
if [[ -d "${HEATMAP_OUTPUT}/raw" ]]; then
  HEATMAP_COUNT="$(find "${HEATMAP_OUTPUT}/raw" -maxdepth 1 -type f -name '*.npy' | wc -l)"
fi
if [[ "${HEATMAP_COUNT}" -eq 4364 && -f "${HEATMAP_OUTPUT}/report.json" ]]; then
  echo "Found all 4,364 heatmaps; skipping generation"
else
  "${PYTHON_BIN}" "${ROOT_DIR}/heatmaps/normal_difference.py" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${HEATMAP_OUTPUT}" \
    --all-defects \
    --raw-only
fi

echo "[2/2] Running resumable SAM inference"
"${PYTHON_BIN}" "${ROOT_DIR}/sam_feedback/iterative_prompt_feedback.py" \
  --data-root "${DATA_ROOT}" \
  --heatmap-dir "${HEATMAP_OUTPUT}/raw" \
  --checkpoint "${CHECKPOINT_PATH}" \
  --model-type "${MODEL_TYPE}" \
  --device cuda \
  --output-dir "${SAM_OUTPUT}" \
  --resume \
  --artifacts masks \
  --report-every 25

echo "Full experiment complete: ${SAM_OUTPUT}/report.json"
