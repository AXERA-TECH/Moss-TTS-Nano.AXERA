#!/usr/bin/env bash
# Create ONNX golden trace locally (moss-quant); no axengine is required here.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
exec "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_autoregressive_trace.py" \
    --work-dir "${WORK_DIR}" \
    --voice "${VOICE:-Junhao}" \
    --text "${TEXT:-欢迎关注模思智能、上海创智学院与复旦大学自然语言处理实验室。}" \
    --seed "${SEED:-1234}" \
    --trace-frames "${TRACE_FRAMES:-3}" \
    "$@"
