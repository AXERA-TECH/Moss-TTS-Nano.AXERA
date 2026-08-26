#!/usr/bin/env bash
# Run only axmodels on the board against a copied local ONNX reference bundle.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EXTRA_ARGS=()
if [[ -n "${REFERENCE_DIR:-}" ]]; then
    EXTRA_ARGS=(--reference-dir "${REFERENCE_DIR}")
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/run_axmodel_board.py" \
    --work-dir "${WORK_DIR}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
