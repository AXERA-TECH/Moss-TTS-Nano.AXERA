#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="${BASELINE_DIR:-}"
DYNAMIC_ONNX="$ROOT_DIR/../MOSS-TTS-Nano/models/onnxsim-dynamic-tts/moss_tts_decode_step.onnx"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  exec bash "$ROOT_DIR/run_board_decode_onnx_batch_test.sh" --help
fi

if [[ -z "$BASELINE_DIR" ]]; then
  while IFS= read -r candidate; do
    if [[ -f "$candidate/run_summary.txt" ]] && \
       grep -q '/MOSS-TTS-Nano.AXERA/models/onnxmodels/tts_decode_step.onnx$' \
         "$candidate/run_summary.txt"; then
      BASELINE_DIR="$candidate"
      break
    fi
  done < <(find "$ROOT_DIR/outputs/decode_onnx_batch" -mindepth 1 -maxdepth 1 \
    -type d -printf '%T@ %p\n' 2>/dev/null | sort -nr | cut -d' ' -f2-)
fi

BEFORE_DIR="$(find "$ROOT_DIR/outputs/decode_onnx_batch" -mindepth 1 -maxdepth 1 \
  -type d -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n1 | cut -d' ' -f2-)"
bash "$ROOT_DIR/run_board_decode_onnx_batch_test.sh" \
  --decode-onnx "$DYNAMIC_ONNX" \
  "$@"

CANDIDATE_DIR="$(find "$ROOT_DIR/outputs/decode_onnx_batch" -mindepth 1 -maxdepth 1 \
  -type d -printf '%T@ %p\n' | sort -nr | head -n1 | cut -d' ' -f2-)"
if [[ -z "$CANDIDATE_DIR" || "$CANDIDATE_DIR" == "$BEFORE_DIR" ]]; then
  echo "[ERROR] candidate batch directory was not created" >&2
  exit 1
fi
if [[ -n "$BASELINE_DIR" && -d "$BASELINE_DIR" ]]; then
  python3 "$ROOT_DIR/cpp/compare_quality_batches.py" \
    --baseline "$BASELINE_DIR" \
    --candidate "$CANDIDATE_DIR" \
    --output "$CANDIDATE_DIR/compare_to_baseline.json"
else
  echo "[WARN] baseline batch not found; skipped byte-for-byte comparison" >&2
fi
