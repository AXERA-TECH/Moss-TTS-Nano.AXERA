#!/usr/bin/env bash
# Compare axmodels only against a shared/mounted ONNX golden trace on the board.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EXTRA_ARGS=()
if [[ -n "${TRACE_DIR:-}" ]]; then
    EXTRA_ARGS=(--trace-dir "${TRACE_DIR}")
fi
exec "${PYTHON_BIN}" "${SCRIPT_DIR}/board_compare_autoregressive_trace.py" \
    --work-dir "${WORK_DIR}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
