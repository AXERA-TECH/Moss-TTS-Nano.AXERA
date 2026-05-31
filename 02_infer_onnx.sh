#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
TEXT="${TEXT:-你好，今天是美好的一天。}"
VOICE="${VOICE:-Junhao}"
SEED="${SEED:-1234}"
MAX_NEW_FRAMES="${MAX_NEW_FRAMES:-128}"
OUTPUT="${OUTPUT:-outputs/onnx_static_reexport.wav}"

mkdir -p outputs

"$PYTHON_BIN" python/infer_local_onnx_static.py \
  --model-dir configs_infer_static \
  --text "$TEXT" \
  --voice "$VOICE" \
  --seed "$SEED" \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --output-audio-path "$OUTPUT"

echo "Output: $ROOT/$OUTPUT"
