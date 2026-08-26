#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOSS_ROOT="$(cd "$WORK_DIR/../../.." && pwd)"
OPTIMIZED_DIR="${OPTIMIZED_DIR:-$MOSS_ROOT/MOSS-TTS-Nano.AXERA.Optimized}"
PROFILE_DIR="$OPTIMIZED_DIR/models/short_static320"

mkdir -p "$PROFILE_DIR/axmodels" "$PROFILE_DIR/configs"
mkdir -p "$PROFILE_DIR/onnxmodels/fp32"
mkdir -p "$PROFILE_DIR/onnxmodels/int8_qdq"
mkdir -p "$PROFILE_DIR/onnxmodels/int8_qoperator"

ln -sfn ../../short_dynamic/axmodels/tts_prefill.axmodel \
  "$PROFILE_DIR/axmodels/tts_prefill.axmodel"
ln -sfn ../../axmodels/tts_local_fixed_sampled_frame.axmodel \
  "$PROFILE_DIR/axmodels/tts_local_fixed_sampled_frame.axmodel"
ln -sfn ../../axmodels/codec_decode.axmodel \
  "$PROFILE_DIR/axmodels/codec_decode.axmodel"

for name in browser_poc_manifest.json tts_browser_onnx_meta.json tokenizer.model; do
  ln -sfn "../../short_dynamic/configs/$name" "$PROFILE_DIR/configs/$name"
done

copy_variant() {
  local source_name="$1"
  local target_name="$2"
  local source_dir="$WORK_DIR/onnx/$source_name"
  local target_dir="$PROFILE_DIR/onnxmodels/$target_name"
  find "$target_dir" -maxdepth 1 -type f -name 'moss_tts_decode_step*' -delete
  cp --reflink=auto "$source_dir/moss_tts_decode_step.onnx" "$target_dir/"
  while IFS= read -r data_file; do
    cp --reflink=auto "$data_file" "$target_dir/"
  done < <(find "$source_dir" -maxdepth 1 -type f -name 'moss_tts_decode_step*.data' | sort)
}

copy_variant fp32_newkv fp32
copy_variant int8_qdq int8_qdq
copy_variant int8_qoperator int8_qoperator

(cd "$PROFILE_DIR" && sha256sum \
  onnxmodels/fp32/moss_tts_decode_step* \
  onnxmodels/int8_qdq/moss_tts_decode_step* \
  onnxmodels/int8_qoperator/moss_tts_decode_step*) \
  > "$PROFILE_DIR/MODEL_SHA256SUMS"

echo "Packaged static320 board profile: $PROFILE_DIR"
cat "$PROFILE_DIR/MODEL_SHA256SUMS"
