#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT/model_convert"

if ! command -v pulsar2 >/dev/null 2>&1; then
  set +u
  source "${NPU_DEV_ENV:?set NPU_DEV_ENV to the Pulsar2 environment script path}"
  set -u
fi

bash build_full8_ptq.sh

AXMODEL_DIR="$ROOT/model_convert/axmodels"
mkdir -p "$AXMODEL_DIR"

cp build-tts_prefill/tts_prefill.axmodel "$AXMODEL_DIR/"
cp build-tts_local_decoder/tts_local_decoder.axmodel "$AXMODEL_DIR/"
cp build-tts_local_fixed_sampled_frame/tts_local_fixed_sampled_frame.axmodel "$AXMODEL_DIR/"
cp build-tts_decode_step/tts_decode_step.axmodel "$AXMODEL_DIR/"
cp build-tts_local_cached_step/tts_local_cached_step.axmodel "$AXMODEL_DIR/"
cp build-codec_encode/codec_encode.axmodel "$AXMODEL_DIR/"
cp build-codec_decode/codec_decode.axmodel "$AXMODEL_DIR/"
cp build-codec_decode_step/codec_decode_step.axmodel "$AXMODEL_DIR/"

if [ "${KEEP_BUILD_DIRS:-0}" != "1" ]; then
  rm -rf \
    build-tts_prefill \
    build-tts_local_decoder \
    build-tts_local_fixed_sampled_frame \
    build-tts_decode_step \
    build-tts_local_cached_step \
    build-codec_encode \
    build-codec_decode \
    build-codec_decode_step
fi

echo "Final axmodels: $AXMODEL_DIR"
