#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONVERT_ROOT="$(cd "$WORK_DIR/../.." && pwd)"
MOSS_ROOT="$(cd "$CONVERT_ROOT/.." && pwd)"
TTS_CKPT="$MOSS_ROOT/MOSS-TTS-Nano/MOSS-TTS-Nano-100M"
CODEC_CKPT="$MOSS_ROOT/MOSS-Audio-Tokenizer/MOSS-Audio-Tokenizer-Nano"
EXPORT_DIR="$WORK_DIR/onnx_export"
CODEC_DIR="$EXPORT_DIR/codec_static"
TTS_STATIC_DIR="$EXPORT_DIR/tts_static"
TTS_FULL8_DIR="$EXPORT_DIR/tts_full8"

source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate moss-quant

export WORK_TMP="$WORK_DIR/.work_tmp"
export TMPDIR="$WORK_TMP/tmp"
export MPLCONFIGDIR="$WORK_TMP/matplotlib"
export XDG_CACHE_HOME="$WORK_TMP/xdg_cache"
export HF_HOME="$WORK_TMP/hf_cache"
export HF_MODULES_CACHE="$HF_HOME/modules"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$HF_MODULES_CACHE"
mkdir -p "$EXPORT_DIR" "$CODEC_DIR" "$TTS_STATIC_DIR" "$TTS_FULL8_DIR"

python "$CONVERT_ROOT/model_convert/exporters/codec/export_nano_static_for_moss_tts.py" \
  --checkpoint-path "$CODEC_CKPT" \
  --output-dir "$CODEC_DIR" \
  --sample-seconds 8 \
  --decode-code-len 128 \
  --decode-step-code-len 4

python "$CONVERT_ROOT/model_convert/exporters/tts/export_hf_to_tts_static_onnx.py" \
  --checkpoint-path "$TTS_CKPT" \
  --output-dir "$TTS_STATIC_DIR" \
  --sample-seq-len 512 \
  --sample-past-len 24 \
  --codec-dir-name "codec_static"

# The exporter writes TTS metadata.  This manifest ties it to the sibling codec
# directory and is copied into tts_full8 by export_full8_static_onnx.py.
cp "$CONVERT_ROOT/configs/browser_poc_manifest.json" "$TTS_STATIC_DIR/browser_poc_manifest.json"
python "$WORK_DIR/write_runtime_manifest.py" --model-dir "$TTS_STATIC_DIR" --codec-dir-name "codec_static"

python "$WORK_DIR/staticize_full8.py" \
  --source-dir "$TTS_STATIC_DIR" \
  --static-tts-dir "$TTS_STATIC_DIR" \
  --output-dir "$TTS_FULL8_DIR" \
  --global-past-len 512 \
  --local-past-len 24 \
  --force

python "$WORK_DIR/prepare_ptq_onnx.py" \
  --tts-full8-dir "$TTS_FULL8_DIR" \
  --codec-dir "$CODEC_DIR" \
  --output-dir "$WORK_DIR/ptq_onnx" \
  --force

python "$WORK_DIR/generate_quant_configs.py" \
  --work-dir "$WORK_DIR" \
  --onnx-dir "$WORK_DIR/ptq_onnx" \
  --defer-calibration

echo "Static ONNX export and PTQ-only ONNX preparation completed: $WORK_DIR"
