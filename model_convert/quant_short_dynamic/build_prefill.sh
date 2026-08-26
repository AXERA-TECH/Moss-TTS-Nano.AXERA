#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 1 || ! "$1" =~ ^(0|2|3)$ ]]; then
  echo "usage: $0 <compiler-check: 0|2|3>" >&2
  exit 2
fi

CHECK_LEVEL="$1"
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$WORK_DIR/configs/tts_prefill.json"
BUILD_TAG="${BUILD_TAG:-tts_prefill_check$CHECK_LEVEL}"
BUILD_DIR="$WORK_DIR/builds/$BUILD_TAG"
LOG="$BUILD_DIR/build_check$CHECK_LEVEL.log"

source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate base
set +u
source /data/huyuan/npu-codebase/script/npu_dev
set -u

export WORK_TMP="$WORK_DIR/.work_tmp"
export TMPDIR="$WORK_TMP/tmp"
export MPLCONFIGDIR="$WORK_TMP/matplotlib"
export XDG_CACHE_HOME="$WORK_TMP/xdg_cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$BUILD_DIR" "$WORK_DIR/axmodels"

[[ -f "$CONFIG" ]] || { echo "missing config: $CONFIG" >&2; exit 1; }

echo "Pulsar2 short prefill build started (check=$CHECK_LEVEL)"
echo "Full log: $LOG"
pulsar2 build \
  --config "$CONFIG" \
  --input_shapes "input_ids:1x256x17;attention_mask:1x256" \
  --output_dir "$BUILD_DIR" \
  --output_name tts_prefill.axmodel \
  --compiler.check "$CHECK_LEVEL" \
  >"$LOG" 2>&1

tail -n 40 "$LOG"
if [[ ! -f "$BUILD_DIR/tts_prefill.axmodel" ]]; then
  echo "build completed without tts_prefill.axmodel" >&2
  exit 1
fi
cp "$BUILD_DIR/tts_prefill.axmodel" "$WORK_DIR/axmodels/tts_prefill_check$CHECK_LEVEL.axmodel"
sha256sum "$BUILD_DIR/tts_prefill.axmodel" | tee "$BUILD_DIR/tts_prefill.axmodel.sha256"
echo "[PASS] short prefill build completed: $BUILD_DIR/tts_prefill.axmodel"
