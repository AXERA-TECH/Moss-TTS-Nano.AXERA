#!/usr/bin/env bash
set -euo pipefail

CHECK_LEVEL="${1:-0}"
if [[ "$CHECK_LEVEL" != "0" && "$CHECK_LEVEL" != "2" && "$CHECK_LEVEL" != "3" ]]; then
  echo "usage: $0 [compiler-check: 0|2|3]" >&2
  exit 2
fi

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$WORK_DIR/configs/experiments/tts_local_fixed_sampled_frame_sampling4_u16.json"
BUILD_DIR="$WORK_DIR/builds/tts_local_fixed_sampled_frame_sampling4_u16"
LOG="$BUILD_DIR/build_check${CHECK_LEVEL}.log"

if [[ "$CHECK_LEVEL" == "0" && -e "$BUILD_DIR/tts_local_fixed_sampled_frame.axmodel" ]]; then
  echo "candidate already exists: $BUILD_DIR/tts_local_fixed_sampled_frame.axmodel" >&2
  echo "refusing to overwrite; move the experiment directory or use check 2/3" >&2
  exit 2
fi

source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate base
set +u
source /data/huyuan/npu-codebase/script/npu_dev
set -u

export WORK_TMP="$WORK_DIR/.work_tmp"
export TMPDIR="$WORK_TMP/tmp"
export MPLCONFIGDIR="$WORK_TMP/matplotlib"
export XDG_CACHE_HOME="$WORK_TMP/xdg_cache"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$BUILD_DIR"

echo "Pulsar2 sampled local-fixed build started (check=$CHECK_LEVEL)"
echo "Config: $CONFIG"
echo "Log:    $LOG"
pulsar2 build \
  --config "$CONFIG" \
  --input_shapes "global_hidden:1x768;repetition_seen_mask:1x16x1024;assistant_random_u:1;audio_random_u:1x16" \
  --output_dir "$BUILD_DIR" \
  --output_name tts_local_fixed_sampled_frame.axmodel \
  --compiler.check "$CHECK_LEVEL" \
  >"$LOG" 2>&1

echo "Pulsar2 sampled local-fixed build completed"
tail -n 40 "$LOG"
echo "Candidate only; accepted axmodels were not modified."
