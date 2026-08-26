#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THREADS="${THREADS:-0 2 4 6 8}"
DECODE_ONNX="$ROOT_DIR/../MOSS-TTS-Nano.AXERA/models/onnxmodels/tts_decode_step.onnx"
BINARY="$ROOT_DIR/cpp/bin/moss_tts_axmodel"
SUITE="$ROOT_DIR/configs/decode_onnx_quality_suite.json"

usage() {
  echo "usage: $0 [options]"
  echo "  --threads \"0 2 4 6 8\""
  echo "  --decode-onnx FILE"
  echo "  --binary FILE"
  echo "  --suite FILE"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --threads) THREADS="$2"; shift 2 ;;
    --decode-onnx) DECODE_ONNX="$2"; shift 2 ;;
    --binary) BINARY="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

read -r -a THREAD_VALUES <<< "$THREADS"
if [[ "${#THREAD_VALUES[@]}" -eq 0 ]]; then
  echo "--threads must contain at least one value" >&2
  exit 2
fi
if [[ "${THREAD_VALUES[0]}" != "0" ]]; then
  echo "--threads must start with 0 so the sweep has a local quality baseline" >&2
  exit 2
fi
for threads in "${THREAD_VALUES[@]}"; do
  if ! [[ "$threads" =~ ^[0-9]+$ ]]; then
    echo "invalid thread count: $threads" >&2
    exit 2
  fi
done
for path in "$DECODE_ONNX" "$BINARY" "$SUITE"; do
  [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 1; }
done

STAMP="$(date +%Y%m%d_%H%M%S)"
SWEEP_DIR="$ROOT_DIR/outputs/decode_onnx_thread_sweep/$STAMP"
SUMMARY="$SWEEP_DIR/summary.tsv"
SENTENCE_RTF="$SWEEP_DIR/sentence_rtf.tsv"
BASELINE_DIR="$SWEEP_DIR/threads_0"
mkdir -p "$SWEEP_DIR"
printf 'threads\tquality\tdecode_calls\tdecode_run_s\tdecode_avg_ms\tgeneration_rtf\trtf\treport_dir\n' > "$SUMMARY"
printf 'threads\tindex\tid\tframes\tduration_s\tinfer_s\trtf\tstop\n' > "$SENTENCE_RTF"

bash "$ROOT_DIR/verify_package.sh" --quick

for threads in "${THREAD_VALUES[@]}"; do
  REPORT_DIR="$SWEEP_DIR/threads_$threads"
  echo "[RUN] decode ONNX intra-op threads=$threads"
  bash "$ROOT_DIR/run_board_decode_onnx_batch_test.sh" \
    --suite "$SUITE" \
    --decode-onnx "$DECODE_ONNX" \
    --decode-onnx-threads "$threads" \
    --binary "$BINARY" \
    --report-dir "$REPORT_DIR"

  quality="PASS"
  if [[ "$threads" != "0" ]]; then
    if ! python3 "$ROOT_DIR/cpp/compare_quality_batches.py" \
      --baseline "$BASELINE_DIR" \
      --candidate "$REPORT_DIR" \
      --output "$REPORT_DIR/compare_to_threads_0.json"; then
      quality="FAIL"
    fi
  fi

  decode_line="$(grep '^ session decode_onnx' "$REPORT_DIR/batch.log" | tail -n1)"
  decode_calls="$(sed -nE 's/^ session decode_onnx +calls= *([0-9]+).*/\1/p' <<< "$decode_line")"
  decode_run_s="$(sed -nE 's/.*onnx_cpu_run=([0-9.]+)s.*/\1/p' <<< "$decode_line")"
  decode_avg_ms="$(awk -v run="$decode_run_s" -v calls="$decode_calls" \
    'BEGIN { printf "%.3f", run * 1000.0 / calls }')"
  generation_rtf="$(awk '/^ generation RTF:/ {print $3; exit}' "$REPORT_DIR/batch.log")"
  rtf="$(awk '/^ RTF:/ {print $2; exit}' "$REPORT_DIR/batch.log")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$threads" "$quality" "$decode_calls" "$decode_run_s" "$decode_avg_ms" \
    "$generation_rtf" "$rtf" "$REPORT_DIR" >> "$SUMMARY"
  awk -F '\t' -v threads="$threads" \
    'BEGIN { OFS="\t" } NR > 1 { print threads, $1, $2, $4, $5, $6, $7, $8 }' \
    "$REPORT_DIR/summary.tsv" >> "$SENTENCE_RTF"
done

BEST_LINE="$(awk -F '\t' 'NR > 1 && $2 == "PASS" {print $5 "\t" $1}' "$SUMMARY" | sort -n | head -n1)"
BEST_AVG_MS="${BEST_LINE%%$'\t'*}"
BEST_THREADS="${BEST_LINE##*$'\t'}"
{
  echo "decode_onnx=$DECODE_ONNX"
  echo "decode_onnx_sha256=$(sha256sum "$DECODE_ONNX" | awk '{print $1}')"
  echo "threads_tested=$THREADS"
  echo "best_threads=$BEST_THREADS"
  echo "best_decode_avg_ms=$BEST_AVG_MS"
  echo "quality_rule=all.tokens.txt and every individual WAV must match threads_0 byte-for-byte"
  echo "summary=$SUMMARY"
  echo "sentence_rtf=$SENTENCE_RTF"
} | tee "$SWEEP_DIR/recommendation.txt"

printf '\nOverall thread summary:\n'
column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
printf '\nPer-sentence RTF summary:\n'
column -t -s $'\t' "$SENTENCE_RTF" 2>/dev/null || cat "$SENTENCE_RTF"
echo "[PASS] thread sweep completed"
echo "[INFO] recommended --decode-onnx-threads $BEST_THREADS"
echo "[INFO] results: $SWEEP_DIR"
