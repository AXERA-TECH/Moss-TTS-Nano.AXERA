#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PROFILE_DIR="$ROOT_DIR/models/short_dynamic"
CONFIG_DIR="$PROFILE_DIR/configs"
AXMODEL_DIR="$PROFILE_DIR/axmodels"
DECODE_ONNX="$PROFILE_DIR/onnxmodels/moss_tts_decode_step.onnx"
SUITE="$ROOT_DIR/configs/short_dynamic_quality_suite.json"
BINARY="$ROOT_DIR/cpp/bin/moss_tts_axmodel"
VOICE="Junhao"
BASE_SEED=1234
MAX_NEW_FRAMES=128
GREEDY_PREFIX_FRAMES=4

STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT_DIR="$ROOT_DIR/outputs/short_dynamic_batch/$STAMP"
REQUEST_DIR="$REPORT_DIR/requests"
WAV_DIR="$REPORT_DIR/wavs"
REQUEST_LIST="$REPORT_DIR/requests.txt"
MANIFEST="$REPORT_DIR/manifest.json"
LOG="$REPORT_DIR/batch.log"
mkdir -p "$REQUEST_DIR" "$WAV_DIR"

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

"$BINARY" \
  --axmodel-dir "$AXMODEL_DIR" \
  --decode-backend onnx \
  --decode-onnx "$DECODE_ONNX" \
  --decode-onnx-threads 0 \
  --request-list "$REQUEST_LIST" \
  --output-wav "$REPORT_DIR/all.wav" \
  --output-wav-dir "$WAV_DIR" \
  --output-tokens "$REPORT_DIR/all.tokens.txt" \
  --chunk-gap-ms 300 \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --seed "$BASE_SEED" \
  --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
  2>&1 | tee "$LOG"

"$PYTHON_BIN" "$ROOT_DIR/cpp/summarize_quality_batch.py" \
  --manifest "$MANIFEST" \
  --log "$LOG" \
  --wav-dir "$WAV_DIR" \
  --output "$REPORT_DIR/sentence_rtf.tsv"

{
  echo "profile=short_dynamic_256"
  echo "report_dir=$REPORT_DIR"
  echo "prefill_seq=256"
  echo "prefill_axmodel=$AXMODEL_DIR/tts_prefill.axmodel"
  echo "prefill_axmodel_sha256=$(sha256sum "$AXMODEL_DIR/tts_prefill.axmodel" | awk '{print $1}')"
  echo "decode_backend=onnx_dynamic_kv"
  echo "decode_onnx=$DECODE_ONNX"
  echo "decode_onnx_sha256=$(sha256sum "$DECODE_ONNX" | awk '{print $1}')"
  echo "decode_onnx_threads=0"
  echo "local_fixed=reused_validated_axmodel"
  echo "codec_decode=reused_validated_128_frame_axmodel"
  echo "assistant_random_u=seeded_random"
  echo "sentence_rtf=$REPORT_DIR/sentence_rtf.tsv"
} | tee "$REPORT_DIR/run_summary.txt"

printf '\nPer-sentence RTF:\n'
column -t -s $'\t' "$REPORT_DIR/sentence_rtf.tsv" 2>/dev/null || cat "$REPORT_DIR/sentence_rtf.tsv"
echo "[PASS] short dynamic batch completed"
echo "[INFO] WAVs: $WAV_DIR"
echo "[INFO] results: $REPORT_DIR"

