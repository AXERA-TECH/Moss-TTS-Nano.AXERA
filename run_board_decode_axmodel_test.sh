#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEXT="明天上午九点，我们一起去公园散步，然后喝一杯热咖啡。"
VOICE="Junhao"
SEED=1234
MAX_NEW_FRAMES=128
GREEDY_PREFIX_FRAMES=4
ASSISTANT_RANDOM_U=0.5
DECODE_AXMODEL="$ROOT_DIR/../MOSS-TTS-Nano.AXERA/models/axmodels/tts_decode_step.axmodel"
LABEL="high_precision_candidate"
CLEAR_UNUSED_KV=1
CHUNK_MAX_TOKENS=0

usage() {
  echo "usage: $0 [options]"
  echo "  --decode-axmodel FILE"
  echo "  --label NAME"
  echo "  --text TEXT"
  echo "  --text-file FILE"
  echo "  --voice NAME"
  echo "  --seed N"
  echo "  --max-new-frames N"
  echo "  --greedy-prefix-frames N"
  echo "  --assistant-random-u U"
  echo "  --random-stop"
  echo "  --clear-unused-kv"
  echo "  --skip-kv-clear"
  echo "  --chunk-max-tokens N"
  echo "  --no-chunk"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --decode-axmodel) DECODE_AXMODEL="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --text) TEXT="$2"; shift 2 ;;
    --text-file) TEXT="$(<"$2")"; shift 2 ;;
    --voice) VOICE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --max-new-frames) MAX_NEW_FRAMES="$2"; shift 2 ;;
    --greedy-prefix-frames) GREEDY_PREFIX_FRAMES="$2"; shift 2 ;;
    --assistant-random-u) ASSISTANT_RANDOM_U="$2"; shift 2 ;;
    --random-stop) ASSISTANT_RANDOM_U=""; shift ;;
    --clear-unused-kv) CLEAR_UNUSED_KV=1; shift ;;
    --skip-kv-clear) CLEAR_UNUSED_KV=0; shift ;;
    --chunk-max-tokens) CHUNK_MAX_TOKENS="$2"; shift 2 ;;
    --no-chunk) CHUNK_MAX_TOKENS=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! -f "$DECODE_AXMODEL" ]]; then
  echo "missing decode AXModel: $DECODE_AXMODEL" >&2
  exit 1
fi
if [[ "$CHUNK_MAX_TOKENS" -lt 0 ]]; then
  echo "--chunk-max-tokens must be non-negative" >&2
  exit 2
fi

SAFE_LABEL="$(printf '%s' "$LABEL" | tr -c '[:alnum:]_.-' '_')"
STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT_DIR="$ROOT_DIR/outputs/decode_axmodel_test/${STAMP}_${SAFE_LABEL}"
mkdir -p "$REPORT_DIR"

bash "$ROOT_DIR/verify_package.sh" --quick
STOP_ARGS=()
if [[ -n "$ASSISTANT_RANDOM_U" ]]; then
  STOP_ARGS+=(--assistant-random-u "$ASSISTANT_RANDOM_U")
fi
KV_ARGS=()
if [[ "$CLEAR_UNUSED_KV" -eq 1 ]]; then
  KV_ARGS+=(--clear-unused-kv)
fi
CHUNK_ARGS=(--no-chunk)
if [[ "$CHUNK_MAX_TOKENS" -gt 0 ]]; then
  CHUNK_ARGS=(--chunk-max-tokens "$CHUNK_MAX_TOKENS")
fi
bash "$ROOT_DIR/run_cpp.sh" \
  --text "$TEXT" \
  --voice "$VOICE" \
  --seed "$SEED" \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
  "${STOP_ARGS[@]}" \
  --decode-backend axmodel \
  --decode-axmodel "$DECODE_AXMODEL" \
  "${KV_ARGS[@]}" \
  "${CHUNK_ARGS[@]}" \
  --output-wav "$REPORT_DIR/decode_axmodel.wav" \
  --output-log "$REPORT_DIR/decode_axmodel.log" \
  --output-tokens "$REPORT_DIR/decode_axmodel.tokens.txt" \
  --request-file "$REPORT_DIR/decode_axmodel.request.txt"

LOG="$REPORT_DIR/decode_axmodel.log"
rtf="$(awk '/^ RTF:/ {print $2; exit}' "$LOG")"
generation_rtf="$(awk '/^ generation RTF:/ {print $3; exit}' "$LOG")"
frames="$(sed -n 's/^ generated frames://p' "$LOG" | head -n1)"
chunks="$(awk '/^ chunks:/ {print $2; exit}' "$LOG")"
audio_duration="$(awk '/^ audio duration:/ {print $3; exit}' "$LOG")"
decode_timing="$(grep '^ session decode[[:space:]]' "$LOG" | tail -n1 || true)"
nonfinite="$(awk '/^ nonfinite:/ {print $2; exit}' "$LOG")"
model_size="$(stat -c %s "$DECODE_AXMODEL")"
model_sha256="$(sha256sum "$DECODE_AXMODEL" | awk '{print $1}')"

status=0
if [[ -z "$frames" || "$frames" -le 0 || "$nonfinite" != "0" ]]; then
  echo "[FAIL] invalid decode AXModel output" >&2
  status=1
fi

{
  echo "report_dir=$REPORT_DIR"
  echo "chain=prefill.axmodel -> local_fixed.axmodel -> decode.axmodel -> codec.axmodel"
  echo "label=$LABEL"
  echo "decode_axmodel=$DECODE_AXMODEL"
  echo "decode_axmodel_size=$model_size"
  echo "decode_axmodel_sha256=$model_sha256"
  echo "text=$TEXT"
  echo "voice=$VOICE"
  echo "seed=$SEED"
  echo "assistant_random_u=${ASSISTANT_RANDOM_U:-seeded_random}"
  echo "clear_unused_kv=$CLEAR_UNUSED_KV"
  echo "chunk_max_tokens=$CHUNK_MAX_TOKENS"
  echo "chunks=$chunks"
  echo "generated_frames=$frames"
  echo "audio_duration=$audio_duration"
  echo "rtf=$rtf"
  echo "generation_rtf=$generation_rtf"
  echo "decode_timing=$decode_timing"
  echo "wav=$REPORT_DIR/decode_axmodel.wav"
  echo "log=$LOG"
} | tee "$REPORT_DIR/summary.txt"

if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi

echo "[PASS] decode AXModel candidate test completed"
echo "[INFO] listen to: $REPORT_DIR/decode_axmodel.wav"
echo "[INFO] results: $REPORT_DIR"
