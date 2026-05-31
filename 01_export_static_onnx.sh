#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
TTS_CKPT="${TTS_CKPT:-$ROOT/models/MOSS-TTS-Nano-100M}"
CODEC_CKPT="${CODEC_CKPT:-$ROOT/models/MOSS-Audio-Tokenizer-Nano}"
TTS_EXPORTER_DIR="$ROOT/model_convert/exporters/tts"
CODEC_EXPORTER_DIR="$ROOT/model_convert/exporters/codec"

STATIC_TTS_DIR="$ROOT/models/static-tts"
STATIC_CODEC_DIR="$ROOT/models/static-codec"
FULL8_TTS_DIR="$ROOT/models/static-tts-full8"
PTQ_ONNX_DIR="$ROOT/model_convert/onnx"

echo "[1/4] Export static codec ONNX"
"$PYTHON_BIN" "$CODEC_EXPORTER_DIR/export_nano_static_for_moss_tts.py" \
  --checkpoint-path "$CODEC_CKPT" \
  --output-dir "$STATIC_CODEC_DIR" \
  --sample-seconds 8 \
  --decode-code-len 128 \
  --decode-step-code-len 4

echo "[2/4] Export static TTS ONNX"
"$PYTHON_BIN" "$TTS_EXPORTER_DIR/export_hf_to_tts_static_onnx.py" \
  --checkpoint-path "$TTS_CKPT" \
  --output-dir "$STATIC_TTS_DIR" \
  --sample-seq-len 512 \
  --sample-past-len 24 \
  --codec-dir-name "$(basename "$STATIC_CODEC_DIR")" \
  --no-onnxsim

echo "[3/4] Staticize decode_step/local_cached_step to full8"
"$PYTHON_BIN" model_convert/export_full8_static_onnx.py \
  --source-dir "$STATIC_TTS_DIR" \
  --static-tts-dir "$STATIC_TTS_DIR" \
  --output-dir "$FULL8_TTS_DIR" \
  --global-past-len 512 \
  --local-past-len 24 \
  --force

echo "[4/4] Copy and patch ONNX for PTQ"
(
  cd model_convert
  "$PYTHON_BIN" prepare_onnx.py --force \
    --tts-full8-dir "$FULL8_TTS_DIR" \
    --codec-sim-dir "$STATIC_CODEC_DIR"
)

echo "[post] Prepare ONNX Runtime validation config"
rm -rf configs_infer_static
mkdir -p configs_infer_static
cp -a configs/. configs_infer_static/

echo "[post] Remove intermediate ONNX export directories"
rm -rf "$STATIC_CODEC_DIR" "$STATIC_TTS_DIR" "$FULL8_TTS_DIR"

echo ""
echo "Done."
echo "Quantizable ONNX: $PTQ_ONNX_DIR"
echo "ONNX Runtime validation config: $ROOT/configs_infer_static"
