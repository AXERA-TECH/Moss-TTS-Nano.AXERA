#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 <model-key> [compiler-check: 0|3]" >&2
  exit 2
fi

MODEL_KEY="$1"
CHECK_LEVEL="${2:-0}"
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG_PATH:-$WORK_DIR/configs/$MODEL_KEY.json}"
BUILD_TAG="${BUILD_TAG:-$MODEL_KEY}"
BUILD_DIR="$WORK_DIR/builds/$BUILD_TAG"
AXMODEL_DIR="$WORK_DIR/axmodels"

if [ ! -f "$CONFIG" ]; then
  echo "Unknown model or configs not generated: $MODEL_KEY" >&2
  exit 2
fi
if [ "$CHECK_LEVEL" != "0" ] && [ "$CHECK_LEVEL" != "3" ]; then
  echo "compiler-check must be 0 or 3" >&2
  exit 2
fi

source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate base
# npu_dev appends to optional variables that may be unset in a strict shell.
set +u
source /data/huyuan/npu-codebase/script/npu_dev
set -u

export WORK_TMP="$WORK_DIR/.work_tmp"
export TMPDIR="$WORK_TMP/tmp"
export MPLCONFIGDIR="$WORK_TMP/matplotlib"
export XDG_CACHE_HOME="$WORK_TMP/xdg_cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$BUILD_DIR" "$AXMODEL_DIR"

LOG="$BUILD_DIR/build_check${CHECK_LEVEL}.log"
echo "Pulsar2 build started: $MODEL_KEY (check=$CHECK_LEVEL)"
echo "Full log: $LOG"
pulsar2 build \
  --config "$CONFIG" \
  --input_shapes "$(python "$WORK_DIR/print_input_shape.py" "$MODEL_KEY")" \
  --output_dir "$BUILD_DIR" \
  --output_name "$MODEL_KEY.axmodel" \
  --compiler.check "$CHECK_LEVEL" \
  >"$LOG" 2>&1

echo "Pulsar2 build completed: $MODEL_KEY"
tail -n 24 "$LOG"

if [ -f "$BUILD_DIR/$MODEL_KEY.axmodel" ]; then
  cp "$BUILD_DIR/$MODEL_KEY.axmodel" "$AXMODEL_DIR/$MODEL_KEY.axmodel"
fi
python "$WORK_DIR/summarize_build.py"
