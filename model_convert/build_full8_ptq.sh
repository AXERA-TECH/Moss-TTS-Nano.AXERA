#!/usr/bin/env bash
# build_full8_ptq.sh
# ==================
# 对全 8 静态 onnxsim ONNX 模型进行 Pulsar2 PTQ 量化（AX650）。
#
# 使用方法（base 环境）：
#   source "$NPU_DEV_ENV"
#   cd moss-tts-nano-onnx-quant-refactor/model_convert
#   bash build_full8_ptq.sh 2>&1 | tee build_full8_ptq.log
#
# 如需单独重建某个模型（清除缓存）：
#   rm -rf build-<model_name>/
#   bash build_full8_ptq.sh
#
# 所有 8 个模型预计耗时约 60-120 分钟。

set -eo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$THIS_DIR"

# 激活 pulsar2 环境（如果尚未激活）
if ! command -v pulsar2 &>/dev/null; then
    source "${NPU_DEV_ENV:?set NPU_DEV_ENV to the Pulsar2 environment script path}"
fi

echo "=============================="
echo "Pulsar2 version: $(pulsar2 version 2>/dev/null || echo 'unknown')"
echo "Build start: $(date)"
echo "=============================="
echo ""

build_if_missing() {
    local label="$1"
    local output_path="$2"
    shift 2
    if [ -f "$output_path" ]; then
        echo "${label} exists, skip: ${output_path}"
        return 0
    fi
    "$@"
}

# ── 1. tts_prefill ──────────────────────────────────────────────────────────
echo "[1/8] Building tts_prefill ..."
build_if_missing "tts_prefill" "build-tts_prefill/tts_prefill.axmodel" \
  pulsar2 build --config config_tts_prefill.json \
    --input_shapes "input_ids:1x512x17;attention_mask:1x512" \
    2>&1 | tee build-tts_prefill.log
echo "  → tts_prefill done"

# ── 2. tts_local_decoder ────────────────────────────────────────────────────
echo "[2/8] Building tts_local_decoder ..."
build_if_missing "tts_local_decoder" "build-tts_local_decoder/tts_local_decoder.axmodel" \
  pulsar2 build --config config_tts_local_decoder.json \
    --input_shapes "global_hidden:1x768;text_token_id:1;audio_prefix_token_ids:1x15" \
    2>&1 | tee build-tts_local_decoder.log
echo "  → tts_local_decoder done"

# ── 3. tts_local_fixed_sampled_frame ────────────────────────────────────────
echo "[3/8] Building tts_local_fixed_sampled_frame ..."
build_if_missing "tts_local_fixed_sampled_frame" "build-tts_local_fixed_sampled_frame/tts_local_fixed_sampled_frame.axmodel" \
  pulsar2 build --config config_tts_local_fixed_sampled_frame.json \
    --input_shapes "global_hidden:1x768;repetition_seen_mask:1x16x1024;assistant_random_u:1" \
    2>&1 | tee build-tts_local_fixed_sampled_frame.log
echo "  → tts_local_fixed_sampled_frame done"

# ── 4. tts_decode_step (全静态 KV, past_seq=512) ────────────────────────────
echo "[4/8] Building tts_decode_step (static KV, past_seq=512) ..."
build_if_missing "tts_decode_step" "build-tts_decode_step/tts_decode_step.axmodel" \
  pulsar2 build --config config_tts_decode_step.json \
    2>&1 | tee build-tts_decode_step.log
echo "  → tts_decode_step done"

# ── 5. tts_local_cached_step (全静态 KV, local_past_seq=24) ────────────────
echo "[5/8] Building tts_local_cached_step (static KV, local_past_seq=24) ..."
build_if_missing "tts_local_cached_step" "build-tts_local_cached_step/tts_local_cached_step.axmodel" \
  pulsar2 build --config config_tts_local_cached_step.json \
    2>&1 | tee build-tts_local_cached_step.log
echo "  → tts_local_cached_step done"

# ── 6. codec_encode ─────────────────────────────────────────────────────────
echo "[6/8] Building codec_encode ..."
build_if_missing "codec_encode" "build-codec_encode/codec_encode.axmodel" \
  pulsar2 build --config config_codec_encode.json \
    --input_shapes "waveform:1x2x387840;input_lengths:1" \
    2>&1 | tee build-codec_encode.log
echo "  → codec_encode done"

# ── 7. codec_decode ─────────────────────────────────────────────────────────
echo "[7/8] Building codec_decode ..."
build_if_missing "codec_decode" "build-codec_decode/codec_decode.axmodel" \
  pulsar2 build --config config_codec_decode.json \
    --input_shapes "audio_codes:1x128x16;audio_code_lengths:1" \
    2>&1 | tee build-codec_decode.log
echo "  → codec_decode done"

# ── 8. codec_decode_step ────────────────────────────────────────────────────
echo "[8/8] Building codec_decode_step ..."
build_if_missing "codec_decode_step" "build-codec_decode_step/codec_decode_step.axmodel" \
  pulsar2 build --config config_codec_decode_step.json \
    --input_shapes "audio_codes:1x4x16;audio_code_lengths:1;transformer_offset_0:1;transformer_offset_1:1;transformer_offset_2:1;transformer_offset_3:1;attn_offset_0:1;attn_cached_keys_0:1x4x500x64;attn_cached_values_0:1x4x500x64;attn_cached_positions_0:1x500;attn_offset_1:1;attn_cached_keys_1:1x4x500x64;attn_cached_values_1:1x4x500x64;attn_cached_positions_1:1x500;attn_offset_2:1;attn_cached_keys_2:1x4x500x64;attn_cached_values_2:1x4x500x64;attn_cached_positions_2:1x500;attn_offset_3:1;attn_cached_keys_3:1x4x500x64;attn_cached_values_3:1x4x500x64;attn_cached_positions_3:1x500;attn_offset_4:1;attn_cached_keys_4:1x4x800x64;attn_cached_values_4:1x4x800x64;attn_cached_positions_4:1x800;attn_offset_5:1;attn_cached_keys_5:1x4x800x64;attn_cached_values_5:1x4x800x64;attn_cached_positions_5:1x800;attn_offset_6:1;attn_cached_keys_6:1x4x1200x64;attn_cached_values_6:1x4x1200x64;attn_cached_positions_6:1x1200;attn_offset_7:1;attn_cached_keys_7:1x4x1200x64;attn_cached_values_7:1x4x1200x64;attn_cached_positions_7:1x1200;attn_offset_8:1;attn_cached_keys_8:1x4x1600x64;attn_cached_values_8:1x4x1600x64;attn_cached_positions_8:1x1600;attn_offset_9:1;attn_cached_keys_9:1x4x1600x64;attn_cached_values_9:1x4x1600x64;attn_cached_positions_9:1x1600;attn_offset_10:1;attn_cached_keys_10:1x4x1600x64;attn_cached_values_10:1x4x1600x64;attn_cached_positions_10:1x1600;attn_offset_11:1;attn_cached_keys_11:1x4x1600x64;attn_cached_values_11:1x4x1600x64;attn_cached_positions_11:1x1600" \
    2>&1 | tee build-codec_decode_step.log
echo "  → codec_decode_step done"

echo ""
echo "=============================="
echo "All 8 models built. Build end: $(date)"
echo "=============================="

# ── 快速汇总：提取每个模型最终输出节点的 cosine 值 ─────────────────────────
echo ""
echo "=== EndToEnd Cosine Summary ==="
for log in build-tts_prefill.log build-tts_local_decoder.log \
           build-tts_local_fixed_sampled_frame.log build-tts_decode_step.log \
           build-tts_local_cached_step.log build-codec_encode.log \
           build-codec_decode.log build-codec_decode_step.log; do
    model="${log%.log}"
    model="${model#build-}"
    if [ -f "$log" ]; then
        # Extract last EndToEnd cosine similarity line
        cosine=$(grep -i "end.to.end\|cosine" "$log" 2>/dev/null | \
                 grep -v "WARNING\|overwrite" | tail -5 || true)
        echo "--- $model ---"
        echo "$cosine"
    fi
done
