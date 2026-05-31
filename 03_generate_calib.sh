#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
CALIB_DIR="${CALIB_DIR:-model_convert/calib_data_static_onnxsim}"
MAX_NEW_FRAMES="${MAX_NEW_FRAMES:-24}"

"$PYTHON_BIN" model_convert/calibration.py \
  --model-dir configs_infer_static \
  --output-dir "$CALIB_DIR" \
  --runtime static \
  --sample-mode fixed \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --codec-decode-step-from-generated

echo "Calibration data: $ROOT/$CALIB_DIR"
