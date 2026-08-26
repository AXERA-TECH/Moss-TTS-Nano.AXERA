#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(cd "$ROOT_DIR/../MOSS-TTS-Nano.AXERA.Realtime" 2>/dev/null && pwd || true)"
TEXT="明天上午九点，我们一起去公园散步，然后喝一杯热咖啡。"
VOICE="Junhao"
SEED=1234
MAX_NEW_FRAMES=128
GREEDY_PREFIX_FRAMES=4
ASSISTANT_RANDOM_U=0.5
TARGET_RTF=1.0
COMPARE_BASELINE=1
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
  echo "  --target-rtf VALUE"
  echo "  --baseline-dir DIR"
  echo "  --no-baseline"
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
    --target-rtf) TARGET_RTF="$2"; shift 2 ;;
    --baseline-dir) BASELINE_DIR="$(cd "$2" && pwd)"; shift 2 ;;
    --no-baseline) COMPARE_BASELINE=0; shift ;;
    --clear-unused-kv) CLEAR_UNUSED_KV=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT_DIR="$ROOT_DIR/outputs/benchmark/$STAMP"
mkdir -p "$REPORT_DIR"

COMMON_ARGS=(
  --text "$TEXT"
  --voice "$VOICE"
  --seed "$SEED"
  --max-new-frames "$MAX_NEW_FRAMES"
  --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES"
  --assistant-random-u "$ASSISTANT_RANDOM_U"
  --verbose
)

OPT_EXTRA_ARGS=()
if [[ "$CLEAR_UNUSED_KV" -eq 1 ]]; then
  OPT_EXTRA_ARGS+=(--clear-unused-kv)
fi

bash "$ROOT_DIR/verify_package.sh" --quick
bash "$ROOT_DIR/run_cpp.sh" \
  "${COMMON_ARGS[@]}" \
  "${OPT_EXTRA_ARGS[@]}" \
  --no-chunk \
  --output-wav "$REPORT_DIR/optimized.wav" \
  --output-log "$REPORT_DIR/optimized.log" \
  --output-tokens "$REPORT_DIR/optimized.tokens.txt" \
  --request-file "$REPORT_DIR/optimized.request.txt"

optimized_rtf="$(awk '/^ RTF:/ {print $2; exit}' "$REPORT_DIR/optimized.log")"
optimized_generation_rtf="$(awk '/^ generation RTF:/ {print $3; exit}' "$REPORT_DIR/optimized.log")"
optimized_frames="$(sed -n 's/^ generated frames://p' "$REPORT_DIR/optimized.log" | head -n1)"
optimized_rms="$(awk '/^ audio RMS:/ {print $3; exit}' "$REPORT_DIR/optimized.log")"
optimized_peak="$(awk '/^ audio peak:/ {print $3; exit}' "$REPORT_DIR/optimized.log")"
optimized_nonfinite="$(awk '/^ nonfinite:/ {print $2; exit}' "$REPORT_DIR/optimized.log")"
optimized_kv_init="$(awk '/^ decode KV init:/ {print $4; exit}' "$REPORT_DIR/optimized.log")"

status=0
if ! awk -v value="$optimized_rtf" -v target="$TARGET_RTF" 'BEGIN { exit !(value < target) }'; then
  echo "[FAIL] optimized RTF $optimized_rtf is not below target $TARGET_RTF" >&2
  status=1
fi
if ! awk -v value="$optimized_generation_rtf" 'BEGIN { exit !(value < 1.0) }'; then
  echo "[FAIL] generation RTF $optimized_generation_rtf is not realtime" >&2
  status=1
fi
if ! awk -v value="$optimized_rms" 'BEGIN { exit !(value > 0.0001) }'; then
  echo "[FAIL] output audio RMS is too small: $optimized_rms" >&2
  status=1
fi
if [[ "$optimized_nonfinite" != "0" || -z "$optimized_frames" || "$optimized_frames" -le 0 ]]; then
  echo "[FAIL] invalid audio or token output" >&2
  status=1
fi

baseline_rtf=""
request_match="not-run"
token_match="not-run"
wav_match="not-run"
if [[ "$COMPARE_BASELINE" -eq 1 ]]; then
  if [[ -z "$BASELINE_DIR" || ! -x "$BASELINE_DIR/cpp/bin/moss_tts_axmodel" ]]; then
    echo "[FAIL] baseline package not found: $BASELINE_DIR" >&2
    status=1
  else
    bash "$BASELINE_DIR/run_cpp.sh" \
      "${COMMON_ARGS[@]}" \
      --output-wav "$REPORT_DIR/baseline.wav" \
      --output-log "$REPORT_DIR/baseline.log" \
      --request-file "$REPORT_DIR/baseline.request.txt"

    baseline_rtf="$(awk '/^ RTF:/ {print $2; exit}' "$REPORT_DIR/baseline.log")"
    if cmp -s "$REPORT_DIR/optimized.request.txt" "$REPORT_DIR/baseline.request.txt"; then
      request_match="yes"
    else
      request_match="no"
      echo "[FAIL] optimized and baseline requests differ" >&2
      status=1
    fi
    grep '^\[frame ' "$REPORT_DIR/optimized.log" > "$REPORT_DIR/optimized.frames.txt" || true
    grep '^\[frame ' "$REPORT_DIR/baseline.log" > "$REPORT_DIR/baseline.frames.txt" || true
    if cmp -s "$REPORT_DIR/optimized.frames.txt" "$REPORT_DIR/baseline.frames.txt"; then
      token_match="yes"
    else
      token_match="no"
      diff -u "$REPORT_DIR/baseline.frames.txt" "$REPORT_DIR/optimized.frames.txt" \
        > "$REPORT_DIR/token_diff.txt" || true
      echo "[FAIL] generated codec tokens differ from Realtime baseline" >&2
      status=1
    fi
    if cmp -s "$REPORT_DIR/optimized.wav" "$REPORT_DIR/baseline.wav"; then
      wav_match="yes"
    else
      wav_match="no"
      echo "[FAIL] WAV differs from Realtime baseline" >&2
      status=1
    fi
  fi
fi

speedup=""
if [[ -n "$baseline_rtf" ]]; then
  speedup="$(awk -v base="$baseline_rtf" -v opt="$optimized_rtf" \
    'BEGIN { if (opt > 0) printf "%.4fx", base / opt }')"
fi

{
  echo "report_dir=$REPORT_DIR"
  echo "text=$TEXT"
  echo "voice=$VOICE"
  echo "seed=$SEED"
  echo "assistant_random_u=$ASSISTANT_RANDOM_U"
  echo "clear_unused_kv=$CLEAR_UNUSED_KV"
  echo "optimized_rtf=$optimized_rtf"
  echo "optimized_generation_rtf=$optimized_generation_rtf"
  echo "optimized_frames=$optimized_frames"
  echo "optimized_audio_rms=$optimized_rms"
  echo "optimized_audio_peak=$optimized_peak"
  echo "optimized_kv_init=$optimized_kv_init"
  echo "baseline_rtf=$baseline_rtf"
  echo "rtf_speedup=$speedup"
  echo "request_match=$request_match"
  echo "token_match=$token_match"
  echo "wav_match=$wav_match"
} | tee "$REPORT_DIR/summary.txt"

if [[ "$status" -ne 0 ]]; then
  echo "[FAIL] benchmark validation failed; results: $REPORT_DIR" >&2
  exit "$status"
fi

echo "[PASS] speed and quality validation completed"
echo "[INFO] results: $REPORT_DIR"
