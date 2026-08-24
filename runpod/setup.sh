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
  vit_h)
    CHECKPOINT_NAME="sam_vit_h_4b8939.pth"
    CHECKPOINT_URL="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
    ;;
  vit_l)
    CHECKPOINT_NAME="sam_vit_l_0b3195.pth"
    CHECKPOINT_URL="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth"
    ;;
  vit_b)
    CHECKPOINT_NAME="sam_vit_b_01ec64.pth"
    CHECKPOINT_URL="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
    ;;
  *)
    echo "Unsupported MODEL_TYPE=${MODEL_TYPE}; choose vit_h, vit_l, or vit_b" >&2
    exit 2
    ;;
esac

echo "[1/3] Installing Python dependencies"
"${PYTHON_BIN}" -m pip install -r "${ROOT_DIR}/runpod/requirements.txt"

mkdir -p "${CHECKPOINT_DIR}"
CHECKPOINT_PATH="${CHECKPOINT_DIR}/${CHECKPOINT_NAME}"
if [[ -s "${CHECKPOINT_PATH}" ]]; then
  echo "[2/3] Checkpoint already exists: ${CHECKPOINT_PATH}"
else
  echo "[2/3] Downloading ${MODEL_TYPE} checkpoint"
  curl --fail --location --retry 5 --retry-delay 2 \
    "${CHECKPOINT_URL}" --output "${CHECKPOINT_PATH}.part"
  mv "${CHECKPOINT_PATH}.part" "${CHECKPOINT_PATH}"
fi

echo "[3/3] Running preflight"
"${PYTHON_BIN}" "${ROOT_DIR}/runpod/preflight.py" \
  --data-root "${DATA_ROOT}" \
  --checkpoint "${CHECKPOINT_PATH}" \
  --output-root "${OUTPUT_ROOT}"

echo
echo "Setup complete. Checkpoint: ${CHECKPOINT_PATH}"
echo "Next: MODEL_TYPE=${MODEL_TYPE} bash ${ROOT_DIR}/runpod/run_smoke.sh"
