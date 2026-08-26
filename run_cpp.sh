#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TEXT="你好，今天是美好的一天。"
VOICE="Junhao"
SEED=1234
MAX_NEW_FRAMES=110
GREEDY_PREFIX_FRAMES=4
# Empty means the model's original seeded continue/end sampling distribution.
ASSISTANT_RANDOM_U=""
CHUNK_MAX_TOKENS=0
CHUNK_GAP_MS=40
DECODE_BACKEND="onnx"
DECODE_ONNX_THREADS=0
AXMODEL_DIR="${AXMODEL_DIR:-$ROOT_DIR/../MOSS-TTS-Nano.AXERA_HUG/models/axmodels_650}"
ONNX_DIR="${ONNX_DIR:-$ROOT_DIR/../MOSS-TTS-Nano.AXERA_HUG/models/onnxmodels}"
DECODE_AXMODEL="$AXMODEL_DIR/tts_decode_step.axmodel"
DECODE_ONNX="$ONNX_DIR/moss_tts_decode_step.onnx"
DECODE_WARMUP_FRAMES=32
BINARY="${BINARY:-$ROOT_DIR/../MOSS-TTS-Nano.AXERA_HUG/bin/moss_tts_ax650/moss_tts_ax650}"
OUTPUT_WAV="$ROOT_DIR/outputs/cpp_tts.wav"
OUTPUT_LOG="$ROOT_DIR/outputs/cpp_tts.log"
OUTPUT_TOKENS=""
REQUEST_FILE="$ROOT_DIR/outputs/cpp_request.txt"
REQUEST_LIST=""
REQUEST_DIR=""
VERBOSE=0
CLEAR_UNUSED_KV=0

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
  echo "  --chunk-max-tokens N"
  echo "  --no-chunk"
  echo "  --chunk-gap-ms N"
  echo "  --decode-backend axmodel|onnx"
  echo "  --axmodel-dir DIR"
  echo "  --decode-axmodel FILE"
  echo "  --decode-onnx-threads N"
  echo "  --decode-warmup-frames N"
  echo "  --onnx-dir DIR"
  echo "  --decode-onnx FILE"
  echo "  --binary FILE"
  echo "  --output-wav FILE"
  echo "  --output-log FILE"
  echo "  --output-tokens FILE"
  echo "  --request-file FILE"
  echo "  --verbose"
  echo "  --clear-unused-kv"
}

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
    --chunk-max-tokens) CHUNK_MAX_TOKENS="$2"; shift 2 ;;
    --no-chunk) CHUNK_MAX_TOKENS=0; shift ;;
    --chunk-gap-ms) CHUNK_GAP_MS="$2"; shift 2 ;;
    --decode-backend) DECODE_BACKEND="$2"; shift 2 ;;
    --axmodel-dir) AXMODEL_DIR="$2"; shift 2 ;;
    --decode-axmodel) DECODE_AXMODEL="$2"; shift 2 ;;
    --decode-onnx-threads) DECODE_ONNX_THREADS="$2"; shift 2 ;;
    --decode-warmup-frames) DECODE_WARMUP_FRAMES="$2"; shift 2 ;;
    --onnx-dir) ONNX_DIR="$2"; shift 2 ;;
    --decode-onnx) DECODE_ONNX="$2"; shift 2 ;;
    --binary) BINARY="$2"; shift 2 ;;
    --output-wav) OUTPUT_WAV="$2"; shift 2 ;;
    --output-log) OUTPUT_LOG="$2"; shift 2 ;;
    --output-tokens) OUTPUT_TOKENS="$2"; shift 2 ;;
    --request-file) REQUEST_FILE="$2"; shift 2 ;;
    --verbose) VERBOSE=1; shift ;;
    --clear-unused-kv) CLEAR_UNUSED_KV=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$CHUNK_MAX_TOKENS" -lt 0 ]]; then
  echo "--chunk-max-tokens must be non-negative" >&2
  exit 2
fi
if [[ "$CHUNK_GAP_MS" -lt 0 ]]; then
  echo "--chunk-gap-ms must be non-negative" >&2
  exit 2
fi

if [[ -z "$OUTPUT_TOKENS" ]]; then
  OUTPUT_TOKENS="${OUTPUT_WAV%.*}.tokens.txt"
fi

for model in tts_prefill.axmodel tts_local_fixed_sampled_frame.axmodel codec_decode.axmodel; do
  if [[ ! -f "$AXMODEL_DIR/$model" ]]; then
    echo "missing model: $AXMODEL_DIR/$model" >&2
    exit 1
  fi
done

if [[ "$DECODE_BACKEND" == "axmodel" ]]; then
  [[ -f "$DECODE_AXMODEL" ]] || {
    echo "missing: $DECODE_AXMODEL" >&2; exit 1;
  }
elif [[ "$DECODE_BACKEND" == "onnx" ]]; then
  if [[ -z "$DECODE_ONNX" ]]; then
    DECODE_ONNX="$ONNX_DIR/moss_tts_decode_step.onnx"
  fi
  [[ -f "$DECODE_ONNX" ]] || { echo "missing: $DECODE_ONNX" >&2; exit 1; }
else
  echo "--decode-backend must be axmodel or onnx" >&2
  exit 2
fi
if [[ ! -x "$BINARY" ]]; then
  echo "missing executable: $BINARY" >&2
  exit 1
fi

mkdir -p \
  "$(dirname "$OUTPUT_WAV")" \
  "$(dirname "$OUTPUT_LOG")" \
  "$(dirname "$OUTPUT_TOKENS")" \
  "$(dirname "$REQUEST_FILE")"

PREPARE_EXTRA_ARGS=()
if [[ -n "$ASSISTANT_RANDOM_U" ]]; then
  PREPARE_EXTRA_ARGS+=(--assistant-random-u "$ASSISTANT_RANDOM_U")
fi

BINARY_REQUEST_ARGS=()
if [[ "$CHUNK_MAX_TOKENS" -gt 0 ]]; then
  REQUEST_LIST="${REQUEST_FILE%.*}.list.txt"
  REQUEST_DIR="${REQUEST_FILE%.*}.chunks"
  "$PYTHON_BIN" "$ROOT_DIR/cpp/prepare_request_batch.py" \
    --config-dir "$ROOT_DIR/configs" \
    --text "$TEXT" \
    --voice "$VOICE" \
    --seed "$SEED" \
    --max-new-frames "$MAX_NEW_FRAMES" \
    --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
    --chunk-max-tokens "$CHUNK_MAX_TOKENS" \
    --request-dir "$REQUEST_DIR" \
    --output-list "$REQUEST_LIST" \
    "${PREPARE_EXTRA_ARGS[@]}"
  BINARY_REQUEST_ARGS+=(--request-list "$REQUEST_LIST")
else
  "$PYTHON_BIN" "$ROOT_DIR/cpp/prepare_request.py" \
    --config-dir "$ROOT_DIR/configs" \
    --text "$TEXT" \
    --voice "$VOICE" \
    --seed "$SEED" \
    --max-new-frames "$MAX_NEW_FRAMES" \
    --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
    --output "$REQUEST_FILE" \
    "${PREPARE_EXTRA_ARGS[@]}"
  BINARY_REQUEST_ARGS+=(--request "$REQUEST_FILE")
fi

EXTRA_ARGS=()
if [[ "$VERBOSE" -eq 1 ]]; then
  EXTRA_ARGS+=(--verbose)
fi
if [[ "$CLEAR_UNUSED_KV" -eq 1 ]]; then
  EXTRA_ARGS+=(--clear-unused-kv)
fi

"$BINARY" \
  --axmodel-dir "$AXMODEL_DIR" \
  --onnx-dir "$ONNX_DIR" \
  --decode-backend "$DECODE_BACKEND" \
  --decode-axmodel "$DECODE_AXMODEL" \
  --decode-onnx "$DECODE_ONNX" \
  --decode-onnx-threads "$DECODE_ONNX_THREADS" \
  --decode-warmup-frames "$DECODE_WARMUP_FRAMES" \
  "${BINARY_REQUEST_ARGS[@]}" \
  --output-wav "$OUTPUT_WAV" \
  --output-tokens "$OUTPUT_TOKENS" \
  --chunk-gap-ms "$CHUNK_GAP_MS" \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --seed "$SEED" \
  --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "$OUTPUT_LOG"

echo "[DONE] wav: $OUTPUT_WAV"
echo "[DONE] log: $OUTPUT_LOG"
echo "[DONE] tokens: $OUTPUT_TOKENS"
if [[ -n "$REQUEST_LIST" ]]; then
  echo "[DONE] chunks: $REQUEST_LIST"
  echo "[DONE] chunk manifest: ${REQUEST_LIST%.*}.json"
fi
