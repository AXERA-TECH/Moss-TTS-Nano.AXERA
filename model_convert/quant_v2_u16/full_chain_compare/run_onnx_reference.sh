#!/usr/bin/env bash
# Run PTQ ONNX full-chain inference locally in moss-quant and write a board bundle.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_onnx_reference.py" \
    --work-dir "${WORK_DIR}" \
    --voice "${VOICE:-Junhao}" \
    --text "${TEXT:-欢迎关注模思智能、上海创智学院与复旦大学自然语言处理实验室。}" \
    --max-new-frames "${MAX_NEW_FRAMES:-32}" \
    --seed "${SEED:-1234}" \
    --sample-mode "${SAMPLE_MODE:-fixed}" \
    "$@"
