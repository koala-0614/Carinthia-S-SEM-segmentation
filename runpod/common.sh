#!/usr/bin/env bash

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ROOT_DIR="$(realpath -m "${ROOT_DIR}")"

require_inside_project() {
  local label="$1"
  local path="$2"
  local resolved
  resolved="$(realpath -m "${path}")"
  case "${resolved}" in
    "${ROOT_DIR}"|"${ROOT_DIR}"/*) ;;
    *)
      echo "Refusing to use ${label} outside project root ${ROOT_DIR}: ${resolved}" >&2
      exit 2
      ;;
  esac
}

validate_runpod_layout() {
  require_inside_project "DATA_ROOT" "${DATA_ROOT}"
  require_inside_project "OUTPUT_ROOT" "${OUTPUT_ROOT}"
  require_inside_project "CHECKPOINT_DIR" "${CHECKPOINT_DIR}"
  echo "Path guard OK: ${ROOT_DIR}"
}
