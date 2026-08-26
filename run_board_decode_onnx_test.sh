#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEXT="明天上午九点，我们一起去公园散步，然后喝一杯热咖啡。"
VOICE="Junhao"
SEED=1234
MAX_NEW_FRAMES=128
GREEDY_PREFIX_FRAMES=4
ASSISTANT_RANDOM_U=0.5
DECODE_ONNX_THREADS=0
DECODE_ONNX="$ROOT_DIR/models/onnxmodels/moss_tts_decode_step.onnx"
BINARY="$ROOT_DIR/cpp/bin/moss_tts_axmodel"

usage() {
  echo "usage: $0 [options]"
  echo "  --text TEXT"
  echo "  --text-file FILE"
  echo "  --voice NAME"
  echo "  --seed N"
  echo "  --max-new-frames N"
  echo "  --greedy-prefix-frames N"
  echo "  --assistant-random-u U"
  echo "  --decode-onnx-threads N"
  echo "  --decode-onnx FILE"
  echo "  --binary FILE"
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
    --decode-onnx-threads) DECODE_ONNX_THREADS="$2"; shift 2 ;;
    --decode-onnx) DECODE_ONNX="$2"; shift 2 ;;
    --binary) BINARY="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT_DIR="$ROOT_DIR/outputs/decode_onnx_test/$STAMP"
mkdir -p "$REPORT_DIR"

bash "$ROOT_DIR/verify_package.sh" --quick
bash "$ROOT_DIR/run_cpp.sh" \
  --text "$TEXT" \
  --voice "$VOICE" \
  --seed "$SEED" \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
  --assistant-random-u "$ASSISTANT_RANDOM_U" \
  --decode-backend onnx \
  --decode-onnx "$DECODE_ONNX" \
  --decode-onnx-threads "$DECODE_ONNX_THREADS" \
  --binary "$BINARY" \
  --no-chunk \
  --output-wav "$REPORT_DIR/decode_onnx.wav" \
  --output-log "$REPORT_DIR/decode_onnx.log" \
  --output-tokens "$REPORT_DIR/decode_onnx.tokens.txt" \
  --request-file "$REPORT_DIR/decode_onnx.request.txt"

LOG="$REPORT_DIR/decode_onnx.log"
rtf="$(awk '/^ RTF:/ {print $2; exit}' "$LOG")"
generation_rtf="$(awk '/^ generation RTF:/ {print $3; exit}' "$LOG")"
frames="$(sed -n 's/^ generated frames://p' "$LOG" | head -n1)"
audio_duration="$(awk '/^ audio duration:/ {print $3; exit}' "$LOG")"
decode_timing="$(grep '^ session decode_onnx' "$LOG" | tail -n1 || true)"
nonfinite="$(awk '/^ nonfinite:/ {print $2; exit}' "$LOG")"
model_size="$(stat -c %s "$DECODE_ONNX")"
model_sha256="$(sha256sum "$DECODE_ONNX" | awk '{print $1}')"
binary_needed="$(readelf -d "$BINARY" | awk '/libonnxruntime/ {gsub(/[\[\]]/, "", $NF); print $NF; exit}')"

status=0
if [[ -z "$frames" || "$frames" -le 0 || "$nonfinite" != "0" ]]; then
  echo "[FAIL] invalid decode ONNX output" >&2
  status=1
fi

{
  echo "report_dir=$REPORT_DIR"
  echo "chain=prefill.axmodel -> local_fixed.axmodel -> decode.onnx -> codec.axmodel"
  echo "text=$TEXT"
  echo "voice=$VOICE"
  echo "seed=$SEED"
  echo "assistant_random_u=$ASSISTANT_RANDOM_U"
  echo "decode_onnx_threads=$DECODE_ONNX_THREADS"
  echo "decode_onnx=$DECODE_ONNX"
  echo "decode_onnx_size=$model_size"
  echo "decode_onnx_sha256=$model_sha256"
  echo "binary=$BINARY"
  echo "binary_onnxruntime=$binary_needed"
  echo "generated_frames=$frames"
  echo "audio_duration=$audio_duration"
  echo "rtf=$rtf"
  echo "generation_rtf=$generation_rtf"
  echo "decode_timing=$decode_timing"
  echo "wav=$REPORT_DIR/decode_onnx.wav"
  echo "log=$LOG"
} | tee "$REPORT_DIR/summary.txt"

if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi

echo "[PASS] decode ONNX replacement test completed"
echo "[INFO] listen to: $REPORT_DIR/decode_onnx.wav"
echo "[INFO] results: $REPORT_DIR"
