#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate moss-quant

export WORK_TMP="$WORK_DIR/.work_tmp"
export TMPDIR="$WORK_TMP/tmp"
export MPLCONFIGDIR="$WORK_TMP/matplotlib"
export XDG_CACHE_HOME="$WORK_TMP/xdg_cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

python "$WORK_DIR/generate_prefill_calibration.py"
python "$WORK_DIR/validate_short_onnx.py"
python "$WORK_DIR/validate_onnx_wav.py"
python "$WORK_DIR/generate_prefill_config.py"
echo "[PASS] onnxsim WAV validation, calibration and Pulsar2 config are ready"
