#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VOICE="Junhao"
BASE_SEED=1234
MAX_NEW_FRAMES=128
GREEDY_PREFIX_FRAMES=4
SUITE="$ROOT_DIR/configs/decode_onnx_quality_suite.json"
DECODE_ONNX="$ROOT_DIR/../MOSS-TTS-Nano.AXERA/models/onnxmodels/tts_decode_step.onnx"
DECODE_ONNX_THREADS=0
BINARY="$ROOT_DIR/cpp/bin/moss_tts_axmodel"
REPORT_DIR=""

usage() {
  echo "usage: $0 [options]"
  echo "  --suite FILE"
  echo "  --voice NAME"
  echo "  --base-seed N"
  echo "  --decode-onnx FILE"
  echo "  --decode-onnx-threads N"
  echo "  --binary FILE"
  echo "  --report-dir DIR"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite) SUITE="$2"; shift 2 ;;
    --voice) VOICE="$2"; shift 2 ;;
    --base-seed) BASE_SEED="$2"; shift 2 ;;
    --decode-onnx) DECODE_ONNX="$2"; shift 2 ;;
    --decode-onnx-threads) DECODE_ONNX_THREADS="$2"; shift 2 ;;
    --binary) BINARY="$2"; shift 2 ;;
    --report-dir) REPORT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! [[ "$DECODE_ONNX_THREADS" =~ ^[0-9]+$ ]]; then
  echo "--decode-onnx-threads must be a non-negative integer" >&2
  exit 2
fi

for path in "$SUITE" "$DECODE_ONNX" "$BINARY"; do
  [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 1; }
done

if [[ -z "$REPORT_DIR" ]]; then
  STAMP="$(date +%Y%m%d_%H%M%S)"
  REPORT_DIR="$ROOT_DIR/outputs/decode_onnx_batch/$STAMP"
fi
REQUEST_DIR="$REPORT_DIR/requests"
WAV_DIR="$REPORT_DIR/wavs"
REQUEST_LIST="$REPORT_DIR/requests.txt"
MANIFEST="$REPORT_DIR/manifest.json"
LOG="$REPORT_DIR/batch.log"
mkdir -p "$REQUEST_DIR" "$WAV_DIR"

bash "$ROOT_DIR/verify_package.sh" --quick
"$PYTHON_BIN" "$ROOT_DIR/cpp/prepare_request_suite.py" \
  --config-dir "$ROOT_DIR/configs" \
  --suite "$SUITE" \
  --voice "$VOICE" \
  --base-seed "$BASE_SEED" \
  --max-new-frames "$MAX_NEW_FRAMES" \
  --greedy-prefix-frames "$GREEDY_PREFIX_FRAMES" \
  --request-dir "$REQUEST_DIR" \
  --output-list "$REQUEST_LIST" \
  --output-manifest "$MANIFEST"

"$BINARY" \
  --axmodel-dir "$ROOT_DIR/models/axmodels" \
  --decode-backend onnx \
  --decode-onnx "$DECODE_ONNX" \
  --decode-onnx-threads "$DECODE_ONNX_THREADS" \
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
  --output "$REPORT_DIR/summary.tsv"

{
  echo "report_dir=$REPORT_DIR"
  echo "decode_onnx=$DECODE_ONNX"
  echo "decode_onnx_sha256=$(sha256sum "$DECODE_ONNX" | awk '{print $1}')"
  echo "decode_onnx_threads=$DECODE_ONNX_THREADS"
  echo "binary=$BINARY"
  echo "binary_onnxruntime=$(readelf -d "$BINARY" | awk '/libonnxruntime/ {gsub(/[\[\]]/, "", $NF); print $NF; exit}')"
  echo "suite=$SUITE"
  echo "voice=$VOICE"
  echo "assistant_random_u=seeded_random"
  echo "combined_wav=$REPORT_DIR/all.wav"
  echo "summary=$REPORT_DIR/summary.tsv"
} | tee "$REPORT_DIR/run_summary.txt"

echo "[PASS] decode ONNX quality batch completed"
echo "[INFO] individual WAVs: $WAV_DIR"
echo "[INFO] summary: $REPORT_DIR/summary.tsv"
