#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONVERT_ROOT="$(cd "$WORK_DIR/../.." && pwd)"
MOSS_ROOT="$(cd "$CONVERT_ROOT/.." && pwd)"
TTS_CKPT="$MOSS_ROOT/MOSS-TTS-Nano/MOSS-TTS-Nano-100M"
EXPORT_DIR="$WORK_DIR/onnx_export/tts_short_256"

source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate moss-quant

export WORK_TMP="$WORK_DIR/.work_tmp"
export TMPDIR="$WORK_TMP/tmp"
export MPLCONFIGDIR="$WORK_TMP/matplotlib"
export XDG_CACHE_HOME="$WORK_TMP/xdg_cache"
export HF_HOME="$WORK_TMP/hf_cache"
export HF_MODULES_CACHE="$HF_HOME/modules"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$HF_MODULES_CACHE"
mkdir -p "$EXPORT_DIR" "$WORK_DIR/reports"

if [[ "${FORCE:-0}" == "1" || ! -f "$EXPORT_DIR/moss_tts_prefill.onnx" || \
      ! -f "$EXPORT_DIR/moss_tts_decode_step.onnx" ]]; then
  python "$CONVERT_ROOT/model_convert/exporters/tts/export_hf_to_tts_static_onnx.py" \
    --checkpoint-path "$TTS_CKPT" \
    --output-dir "$EXPORT_DIR" \
    --sample-seq-len 256 \
    --sample-past-len 24 \
    --codec-dir-name codec_static_128
else
  echo "[SKIP] short ONNX export already exists; set FORCE=1 to re-export"
fi

python "$WORK_DIR/simplify_short_onnx.py"
python "$WORK_DIR/patch_short_prefill.py"
python "$WORK_DIR/write_profile_manifest.py"
echo "[PASS] onnxsim short prefill and dynamic decode are ready: $WORK_DIR/onnxsim/tts_short_256"
