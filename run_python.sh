#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TEXT="你好，今天是美好的一天。"
VOICE="Junhao"
SEED=1234
MAX_NEW_FRAMES=110
GREEDY_PREFIX_FRAMES=4
ASSISTANT_RANDOM_U=""
LOCAL_FIXED_BACKEND="axmodel"
PREFILL_BACKEND="axmodel"
DECODE_BACKEND="onnx"
CONFIG_DIR="${CONFIG_DIR:-$ROOT_DIR/configs}"
AXMODEL_DIR="${AXMODEL_DIR:-$ROOT_DIR/../MOSS-TTS-Nano.AXERA_HUG/models/axmodels_650}"
ONNX_DIR="${ONNX_DIR:-$ROOT_DIR/../MOSS-TTS-Nano.AXERA_HUG/models/onnxmodels}"
OUTPUT_WAV="$ROOT_DIR/outputs/python_decode_onnx.wav"
OUTPUT_LOG="$ROOT_DIR/outputs/python_decode_onnx.log"

usage() {
  echo "usage: $0 [options]"
  echo "  --text TEXT"
  echo "  --text-file FILE"
  echo "  --voice NAME"
  echo "  --seed N"
  echo "  --max-new-frames N"
  echo "  --greedy-prefix-frames N"
  echo "  --assistant-random-u U"
  echo "  --random-stop"
  echo "  --local-fixed-backend axmodel|onnx"
  echo "  --prefill-backend axmodel|onnx"
  echo "  --decode-backend axmodel|onnx"
  echo "  --config-dir DIR"
  echo "  --axmodel-dir DIR"
  echo "  --onnx-dir DIR"
  echo "  --output-wav FILE"
  echo "  --output-log FILE"
  echo "  --debug"
}

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --text) TEXT="$2"; shift 2 ;;
    --text-file) TEXT="$(<"$2")"; shift 2 ;;
    --voice) VOICE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --max-new-frames) MAX_NEW_FRAMES="$2"; shift 2 ;;
    --greedy-prefix-frames) GREEDY_PREFIX_FRAMES="$2"; shift 2 ;;
    --assistant-random-u) ASSISTANT_RANDOM_U="$2"; shift 2 ;;
    --random-stop) ASSISTANT_RANDOM_U=""; shift ;;
    --local-fixed-backend) LOCAL_FIXED_BACKEND="$2"; shift 2 ;;
    --prefill-backend) PREFILL_BACKEND="$2"; shift 2 ;;
    --decode-backend) DECODE_BACKEND="$2"; shift 2 ;;
    --config-dir) CONFIG_DIR="$2"; shift 2 ;;
    --axmodel-dir) AXMODEL_DIR="$2"; shift 2 ;;
    --onnx-dir) ONNX_DIR="$2"; shift 2 ;;
    --output-wav) OUTPUT_WAV="$2"; shift 2 ;;
    --output-log) OUTPUT_LOG="$2"; shift 2 ;;
    --debug) EXTRA_ARGS+=(--debug); shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "$ASSISTANT_RANDOM_U" ]]; then
  EXTRA_ARGS+=(--assistant-random-u "$ASSISTANT_RANDOM_U")
fi

mkdir -p "$(dirname "$OUTPUT_WAV")" "$(dirname "$OUTPUT_LOG")"

"$PYTHON_BIN" "$ROOT_DIR/python/infer_moss_tts.py" \
  --config-dir "$CONFIG_DIR" \
  --axmodel-dir "$AXMODEL_DIR" \
  --onnx-dir "$ONNX_DIR" \
  --prefill-backend "$PREFILL_BACKEND" \
  --decode-backend "$DECODE_BACKEND" \
  --local-fixed-backend "$LOCAL_FIXED_BACKEND" \
  --text "$TEXT" \
  --voice "$VOICE" \
  --sample-mode fixed \
  --do-sample 1 \
  --streaming 0 \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --seed "$SEED" \
  --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
  --output-audio-path "$OUTPUT_WAV" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "$OUTPUT_LOG"

echo "[DONE] wav: $OUTPUT_WAV"
echo "[DONE] log: $OUTPUT_LOG"
