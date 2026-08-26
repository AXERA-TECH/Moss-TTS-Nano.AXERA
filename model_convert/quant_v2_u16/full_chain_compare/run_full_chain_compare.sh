#!/usr/bin/env bash
# Two-stage MOSS-TTS full-chain comparison.  ONNX stays on the host; axmodels
# run only on the AXERA board.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE="${STAGE:-onnx_reference}"

case "${STAGE}" in
    onnx_reference|onnx)
        exec "${SCRIPT_DIR}/run_onnx_reference.sh" "$@"
        ;;
    axmodel|board)
        exec "${SCRIPT_DIR}/run_axmodel_board.sh" "$@"
        ;;
    *)
        echo "STAGE must be onnx_reference (host) or axmodel (board), got: ${STAGE}" >&2
        exit 2
        ;;
esac
