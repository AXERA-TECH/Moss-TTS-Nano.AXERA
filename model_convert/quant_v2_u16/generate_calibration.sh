#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONVERT_ROOT="$(cd "$WORK_DIR/../.." && pwd)"
MODEL_DIR="$WORK_DIR/onnx_export/tts_full8"
CALIB_DIR="$WORK_DIR/calibration"

source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate moss-quant

export WORK_TMP="$WORK_DIR/.work_tmp"
export TMPDIR="$WORK_TMP/tmp"
export MPLCONFIGDIR="$WORK_TMP/matplotlib"
export XDG_CACHE_HOME="$WORK_TMP/xdg_cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

# Six short prompts cover Chinese, English, numbers and punctuation without
# needlessly extending CPU autoregressive calibration time.  Frames can be
# increased through MAX_NEW_FRAMES after the first successful pass.
python "$CONVERT_ROOT/model_convert/calibration.py" \
  --model-dir "$MODEL_DIR" \
  --output-dir "$CALIB_DIR" \
  --runtime static \
  --sample-mode fixed \
  --max-new-frames "${MAX_NEW_FRAMES:-32}" \
  --codec-decode-step-from-generated \
  --text "欢迎关注模思智能，语音合成正在边缘设备上运行。" \
  --text "今天北京气温二十五摄氏度，预计下午有小雨。" \
  --text "请将订单号 A-2026-0723 的状态更新为已完成。" \
  --text "Hello, this calibration sample checks clear and natural speech." \
  --text "Numbers 0, 1, 12.5 and 2048 should be represented consistently." \
  --text "短句、长句、停顿和问号？都应该覆盖到。"

python "$WORK_DIR/generate_quant_configs.py" \
  --work-dir "$WORK_DIR" \
  --onnx-dir "$WORK_DIR/ptq_onnx" \
  --calib-dir "$CALIB_DIR"

echo "Calibration completed and U16/S32 configs regenerated: $WORK_DIR/configs"
