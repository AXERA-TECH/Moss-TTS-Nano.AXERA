#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PROFILE_DIR="$ROOT_DIR/models/short_static320"
CONFIG_DIR="$PROFILE_DIR/configs"
AXMODEL_DIR="$PROFILE_DIR/axmodels"
SUITE="$ROOT_DIR/configs/short_dynamic_quality_suite.json"
BINARY="$ROOT_DIR/cpp/bin/moss_tts_axmodel"
VOICE="Junhao"
BASE_SEED=1234
MAX_NEW_FRAMES="${MAX_NEW_FRAMES:-96}"
GREEDY_PREFIX_FRAMES=4
DECODE_ONNX_THREADS="${DECODE_ONNX_THREADS:-0}"
DECODE_WARMUP_FRAMES="${DECODE_WARMUP_FRAMES:-32}"
VARIANTS="${VARIANTS:-fp32 int8_qdq int8_qoperator}"

STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT_DIR="$ROOT_DIR/outputs/short_static320_ab/$STAMP"
REQUEST_DIR="$REPORT_DIR/requests"
REQUEST_LIST="$REPORT_DIR/requests.txt"
MANIFEST="$REPORT_DIR/manifest.json"
ALL_RTF="$REPORT_DIR/all_sentence_rtf.tsv"
HASHES="$REPORT_DIR/quality_hashes.tsv"
mkdir -p "$REQUEST_DIR"

bash "$ROOT_DIR/verify_package.sh" --quick
"$PYTHON_BIN" "$ROOT_DIR/cpp/prepare_request_suite.py" \
  --config-dir "$CONFIG_DIR" \
  --suite "$SUITE" \
  --voice "$VOICE" \
  --base-seed "$BASE_SEED" \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
  --request-dir "$REQUEST_DIR" \
  --output-list "$REQUEST_LIST" \
  --output-manifest "$MANIFEST"

printf 'variant\tindex\tid\ttokens\tframes\tduration_s\tinfer_s\trtf\tstop\twav\ttext\n' > "$ALL_RTF"
printf 'variant\tdecode_sha256\ttokens_sha256\tall_wav_sha256\n' > "$HASHES"

for variant in $VARIANTS; do
  case "$variant" in
    fp32|int8_qdq|int8_qoperator) ;;
    *) echo "[ERROR] unsupported variant: $variant" >&2; exit 2 ;;
  esac
  DECODE_ONNX="$PROFILE_DIR/onnxmodels/$variant/moss_tts_decode_step.onnx"
  VARIANT_DIR="$REPORT_DIR/$variant"
  WAV_DIR="$VARIANT_DIR/wavs"
  LOG="$VARIANT_DIR/batch.log"
  SUMMARY="$VARIANT_DIR/sentence_rtf.tsv"
  mkdir -p "$WAV_DIR"

  "$BINARY" \
    --axmodel-dir "$AXMODEL_DIR" \
    --decode-backend onnx \
    --decode-onnx "$DECODE_ONNX" \
    --decode-onnx-threads "$DECODE_ONNX_THREADS" \
    --decode-warmup-frames "$DECODE_WARMUP_FRAMES" \
    --request-list "$REQUEST_LIST" \
    --output-wav "$VARIANT_DIR/all.wav" \
    --output-wav-dir "$WAV_DIR" \
    --output-tokens "$VARIANT_DIR/all.tokens.txt" \
    --chunk-gap-ms 300 \
    --max-new-frames "$MAX_NEW_FRAMES" \
    --seed "$BASE_SEED" \
    --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
    2>&1 | tee "$LOG"

  "$PYTHON_BIN" "$ROOT_DIR/cpp/summarize_quality_batch.py" \
    --manifest "$MANIFEST" \
    --log "$LOG" \
    --wav-dir "$WAV_DIR" \
    --output "$SUMMARY"

  awk -v variant="$variant" 'BEGIN{FS=OFS="\t"} NR>1{print variant,$0}' \
    "$SUMMARY" >> "$ALL_RTF"
  decode_sha256="$(sha256sum "$DECODE_ONNX" | awk '{print $1}')"
  tokens_sha256="$(sha256sum "$VARIANT_DIR/all.tokens.txt" | awk '{print $1}')"
  wav_sha256="$(sha256sum "$VARIANT_DIR/all.wav" | awk '{print $1}')"
  printf '%s\t%s\t%s\t%s\n' \
    "$variant" "$decode_sha256" "$tokens_sha256" "$wav_sha256" >> "$HASHES"

  overall_rtf="$(awk -F '\t' 'NR>1{s+=$7;n++} END{if(n) printf "%.4f",s/n}' "$SUMMARY")"
  steady_rtf="$(awk -F '\t' 'NR>2{s+=$7;n++} END{if(n) printf "%.4f",s/n}' "$SUMMARY")"
  decode_line="$(grep 'session decode_onnx' "$LOG" | tail -n1 || true)"
  first_decode_line="$(grep '^\[chunk 0 decode\]' "$LOG" | tail -n1 || true)"
  steady_decode_ms="$(grep '^\[chunk [1-9][0-9]* decode\]' "$LOG" | \
    sed -n 's/.*avg_ms=\([0-9.]*\).*/\1/p' | \
    awk '{s+=$1;n++} END{if(n) printf "%.3f",s/n}')"
  decode_total_bytes="$(find "$(dirname "$DECODE_ONNX")" -maxdepth 1 -type f \
    -name 'moss_tts_decode_step*' -printf '%s\n' | awk '{s+=$1} END{print s+0}')"
  {
    echo "variant=$variant"
    echo "decode_onnx=$DECODE_ONNX"
    echo "decode_sha256=$decode_sha256"
    echo "decode_total_bytes=$decode_total_bytes"
    echo "decode_onnx_threads=$DECODE_ONNX_THREADS"
    echo "decode_warmup_frames=$DECODE_WARMUP_FRAMES"
    echo "max_new_frames=$MAX_NEW_FRAMES"
    echo "mean_sentence_rtf=$overall_rtf"
    echo "steady_sentence_rtf_excluding_first=$steady_rtf"
    echo "decode_timing=$decode_line"
    echo "first_sentence_decode=$first_decode_line"
    echo "steady_sentence_mean_decode_ms=$steady_decode_ms"
    echo "tokens_sha256=$tokens_sha256"
    echo "all_wav_sha256=$wav_sha256"
  } > "$VARIANT_DIR/run_summary.txt"

  printf '\n[%s] Per-sentence RTF:\n' "$variant"
  column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
  echo "[$variant] mean_rtf=$overall_rtf steady_rtf=$steady_rtf"
  echo "[$variant] $decode_line"
done

printf '\nAll variants, per-sentence RTF:\n'
column -t -s $'\t' "$ALL_RTF" 2>/dev/null || cat "$ALL_RTF"
printf '\nQuality hashes (matching token/WAV hashes mean byte-identical output):\n'
column -t -s $'\t' "$HASHES" 2>/dev/null || cat "$HASHES"
echo "[PASS] static320 FP32/INT8 A/B completed"
echo "[INFO] results: $REPORT_DIR"
