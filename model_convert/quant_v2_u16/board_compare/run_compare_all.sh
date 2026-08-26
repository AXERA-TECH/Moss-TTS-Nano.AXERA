#!/usr/bin/env bash
# Run all seven non-codec_encode models on an AXERA board.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/compare_onnx_axmodel.py" \
    --work-dir "${WORK_DIR}" \
    --sample-index "${SAMPLE_INDEX:-0}" \
    --min-cosine "${MIN_COSINE:-0.98}" \
    "$@"
