#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEXT="明天上午九点，我们一起去公园散步，然后喝一杯热咖啡。"
VOICE="Junhao"
SEED=1234
MAX_NEW_FRAMES=128
GREEDY_PREFIX_FRAMES=4
CHUNK_MAX_TOKENS=12
CHUNK_GAP_MS=40
TARGET_RTF=1.0
ASSISTANT_RANDOM_U=""

usage() {
  echo "usage: $0 [options]"
  echo "  --text TEXT"
  echo "  --text-file FILE"
  echo "  --voice NAME"
  echo "  --seed N"
  echo "  --max-new-frames N"
  echo "  --greedy-prefix-frames N"
  echo "  --chunk-max-tokens N"
  echo "  --chunk-gap-ms N"
  echo "  --target-rtf VALUE"
  echo "  --assistant-random-u U   diagnostic only; default is seeded random sampling"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --text) TEXT="$2"; shift 2 ;;
    --text-file) TEXT="$(<"$2")"; shift 2 ;;
    --voice) VOICE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --max-new-frames) MAX_NEW_FRAMES="$2"; shift 2 ;;
    --greedy-prefix-frames) GREEDY_PREFIX_FRAMES="$2"; shift 2 ;;
    --chunk-max-tokens) CHUNK_MAX_TOKENS="$2"; shift 2 ;;
    --chunk-gap-ms) CHUNK_GAP_MS="$2"; shift 2 ;;
    --target-rtf) TARGET_RTF="$2"; shift 2 ;;
    --assistant-random-u) ASSISTANT_RANDOM_U="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT_DIR="$ROOT_DIR/outputs/quality_test/$STAMP"
OUTPUT_WAV="$REPORT_DIR/quality.wav"
OUTPUT_LOG="$REPORT_DIR/quality.log"
OUTPUT_TOKENS="$REPORT_DIR/quality.tokens.txt"
REQUEST_FILE="$REPORT_DIR/quality.request.txt"
mkdir -p "$REPORT_DIR"

EXTRA_ARGS=()
if [[ -n "$ASSISTANT_RANDOM_U" ]]; then
  EXTRA_ARGS+=(--assistant-random-u "$ASSISTANT_RANDOM_U")
fi

bash "$ROOT_DIR/verify_package.sh" --quick
bash "$ROOT_DIR/run_cpp.sh" \
  --text "$TEXT" \
  --voice "$VOICE" \
  --seed "$SEED" \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
  --chunk-max-tokens "$CHUNK_MAX_TOKENS" \
  --chunk-gap-ms "$CHUNK_GAP_MS" \
  --output-wav "$OUTPUT_WAV" \
  --output-log "$OUTPUT_LOG" \
  --output-tokens "$OUTPUT_TOKENS" \
  --request-file "$REQUEST_FILE" \
  "${EXTRA_ARGS[@]}"

REQUEST_MANIFEST="${REQUEST_FILE%.*}.list.json"
rtf="$(awk '/^ RTF:/ {print $2; exit}' "$OUTPUT_LOG")"
generation_rtf="$(awk '/^ generation RTF:/ {print $3; exit}' "$OUTPUT_LOG")"
chunks="$(awk '/^ chunks:/ {print $2; exit}' "$OUTPUT_LOG")"
frames="$(sed -n 's/^ generated frames://p' "$OUTPUT_LOG" | head -n1)"
audio_duration="$(awk '/^ audio duration:/ {print $3; exit}' "$OUTPUT_LOG")"
audio_rms="$(awk '/^ audio RMS:/ {print $3; exit}' "$OUTPUT_LOG")"
audio_peak="$(awk '/^ audio peak:/ {print $3; exit}' "$OUTPUT_LOG")"
nonfinite="$(awk '/^ nonfinite:/ {print $2; exit}' "$OUTPUT_LOG")"
model_load_time="$(awk '/^ model load time:/ {print $4; exit}' "$OUTPUT_LOG")"

status=0
if ! awk -v value="$rtf" -v target="$TARGET_RTF" 'BEGIN { exit !(value < target) }'; then
  echo "[FAIL] RTF $rtf is not below target $TARGET_RTF" >&2
  status=1
fi
if ! awk -v value="$generation_rtf" 'BEGIN { exit !(value < 1.0) }'; then
  echo "[FAIL] generation RTF $generation_rtf is not realtime" >&2
  status=1
fi
if ! awk -v value="$audio_rms" 'BEGIN { exit !(value > 0.0001) }'; then
  echo "[FAIL] output audio RMS is too small: $audio_rms" >&2
  status=1
fi
if [[ "$nonfinite" != "0" || -z "$frames" || "$frames" -le 0 ]]; then
  echo "[FAIL] invalid audio or token output" >&2
  status=1
fi

{
  echo "report_dir=$REPORT_DIR"
  echo "text=$TEXT"
  echo "voice=$VOICE"
  echo "seed=$SEED"
  echo "assistant_random_u=${ASSISTANT_RANDOM_U:-seeded-random}"
  echo "chunk_max_tokens=$CHUNK_MAX_TOKENS"
  echo "chunks=$chunks"
  echo "generated_frames=$frames"
  echo "audio_duration=$audio_duration"
  echo "rtf=$rtf"
  echo "generation_rtf=$generation_rtf"
  echo "audio_rms=$audio_rms"
  echo "audio_peak=$audio_peak"
  echo "model_load_time=$model_load_time"
  echo "wav=$OUTPUT_WAV"
  echo "log=$OUTPUT_LOG"
  echo "tokens=$OUTPUT_TOKENS"
  echo "request_manifest=$REQUEST_MANIFEST"
  echo "chunk_results:"
  grep '^\[chunk [0-9][0-9]* result\]' "$OUTPUT_LOG" || true
} | tee "$REPORT_DIR/summary.txt"

if [[ "$status" -ne 0 ]]; then
  echo "[FAIL] quality test failed; results: $REPORT_DIR" >&2
  exit "$status"
fi

echo "[PASS] quality test completed; listen to: $OUTPUT_WAV"
echo "[INFO] verify that the final chunk is spoken: 然后喝一杯热咖啡。"
echo "[INFO] results: $REPORT_DIR"
