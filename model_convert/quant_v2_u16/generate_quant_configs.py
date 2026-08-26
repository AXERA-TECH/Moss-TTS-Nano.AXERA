#!/usr/bin/env python3
"""Generate v2 Pulsar2 configs from real ONNX input interfaces and calibration tars."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import onnx


MODEL_SPECS: tuple[dict[str, str], ...] = (
    {"key": "tts_prefill", "onnx": "moss_tts_prefill.onnx", "calib": "prefill", "shape": "input_ids:1x512x17;attention_mask:1x512"},
    {"key": "tts_decode_step", "onnx": "moss_tts_decode_step.onnx", "calib": "decode", "shape": "input_ids:1x1x17;past_valid_lengths:1;past_key_0:1x512x12x64;past_value_0:1x512x12x64;past_key_1:1x512x12x64;past_value_1:1x512x12x64;past_key_2:1x512x12x64;past_value_2:1x512x12x64;past_key_3:1x512x12x64;past_value_3:1x512x12x64;past_key_4:1x512x12x64;past_value_4:1x512x12x64;past_key_5:1x512x12x64;past_value_5:1x512x12x64;past_key_6:1x512x12x64;past_value_6:1x512x12x64;past_key_7:1x512x12x64;past_value_7:1x512x12x64;past_key_8:1x512x12x64;past_value_8:1x512x12x64;past_key_9:1x512x12x64;past_value_9:1x512x12x64;past_key_10:1x512x12x64;past_value_10:1x512x12x64;past_key_11:1x512x12x64;past_value_11:1x512x12x64"},
    {"key": "tts_local_decoder", "onnx": "moss_tts_local_decoder.onnx", "calib": "local_decoder", "shape": "global_hidden:1x768;text_token_id:1;audio_prefix_token_ids:1x15"},
    {"key": "tts_local_cached_step", "onnx": "moss_tts_local_cached_step.onnx", "calib": "local_cached_step", "shape": "global_hidden:1x768;text_token_id:1;audio_token_id:1;channel_index:1;step_type:1;past_valid_lengths:1;local_past_key_0:1x24x12x64;local_past_value_0:1x24x12x64"},
    {"key": "tts_local_fixed_sampled_frame", "onnx": "moss_tts_local_fixed_sampled_frame.onnx", "calib": "local_fixed_sampled_frame", "shape": "global_hidden:1x768;repetition_seen_mask:1x16x1024;assistant_random_u:1"},
    {"key": "codec_encode", "onnx": "moss_audio_tokenizer_encode.onnx", "calib": "codec_encode", "shape": "waveform:1x2x387840;input_lengths:1"},
    {"key": "codec_decode", "onnx": "moss_audio_tokenizer_decode_full.onnx", "calib": "codec_decode", "shape": "audio_codes:1x128x16;audio_code_lengths:1"},
    {"key": "codec_decode_step", "onnx": "moss_audio_tokenizer_decode_step.onnx", "calib": "codec_decode_step", "shape": "audio_codes:1x4x16;audio_code_lengths:1;transformer_offset_0:1;transformer_offset_1:1;transformer_offset_2:1;transformer_offset_3:1;attn_offset_0:1;attn_cached_keys_0:1x4x500x64;attn_cached_values_0:1x4x500x64;attn_cached_positions_0:1x500;attn_offset_1:1;attn_cached_keys_1:1x4x500x64;attn_cached_values_1:1x4x500x64;attn_cached_positions_1:1x500;attn_offset_2:1;attn_cached_keys_2:1x4x500x64;attn_cached_values_2:1x4x500x64;attn_cached_positions_2:1x500;attn_offset_3:1;attn_cached_keys_3:1x4x500x64;attn_cached_values_3:1x4x500x64;attn_cached_positions_3:1x500;attn_offset_4:1;attn_cached_keys_4:1x4x800x64;attn_cached_values_4:1x4x800x64;attn_cached_positions_4:1x800;attn_offset_5:1x4x800x64;attn_cached_values_5:1x4x800x64;attn_cached_positions_5:1x800;attn_offset_6:1x4x1200x64;attn_cached_values_6:1x4x1200x64;attn_cached_positions_6:1x1200;attn_offset_7:1x4x1200x64;attn_cached_values_7:1x4x1200x64;attn_cached_positions_7:1x1200;attn_offset_8:1x4x1600x64;attn_cached_values_8:1x4x1600x64;attn_cached_positions_8:1x1600;attn_offset_9:1x4x1600x64;attn_cached_values_9:1x4x1600x64;attn_cached_positions_9:1x1600;attn_offset_10:1x4x1600x64;attn_cached_values_10:1x4x1600x64;attn_cached_positions_10:1x1600;attn_offset_11:1x4x1600x64;attn_cached_values_11:1x4x1600x64;attn_cached_positions_11:1x1600"},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--onnx-dir", required=True)
    parser.add_argument("--calib-dir")
    parser.add_argument("--defer-calibration", action="store_true")
    return parser.parse_args()


def onnx_interface(path: Path) -> tuple[list[str], str]:
    model = onnx.load_model(str(path), load_external_data=False)
    initializers = {init.name for init in model.graph.initializer}
    inputs = [item for item in model.graph.input if item.name not in initializers]
    shape_items: list[str] = []
    for item in inputs:
        dims: list[str] = []
        for dim in item.type.tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(str(dim.dim_value))
            elif dim.dim_param:
                dims.append(dim.dim_param)
            else:
                raise ValueError(f"Unresolved static shape for input {item.name} in {path}")
        shape_items.append(f"{item.name}:{'x'.join(dims)}")
    return [item.name for item in inputs], ";".join(shape_items)


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir).expanduser().resolve()
    onnx_dir = Path(args.onnx_dir).expanduser().resolve()
    calib_dir = Path(args.calib_dir).expanduser().resolve() if args.calib_dir else work_dir / "calibration"
    config_dir = work_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    manifest_models: list[dict[str, Any]] = []

    for spec in MODEL_SPECS:
        key = spec["key"]
        # KV-cache feeds are large.  A bounded representative subset keeps
        # Pulsar2 calibration practical without falling back to one sample.
        calibration_size = 32 if key in {"tts_decode_step", "tts_local_cached_step", "codec_decode_step"} else 24
        onnx_path = onnx_dir / spec["onnx"]
        if not onnx_path.exists():
            raise FileNotFoundError(onnx_path)
        input_names, input_shapes = onnx_interface(onnx_path)
        input_configs = []
        missing_archives: list[str] = []
        for name in input_names:
            archive = calib_dir / spec["calib"] / f"{name}.tar.gz"
            if not archive.exists():
                missing_archives.append(str(archive))
            input_configs.append({
                "tensor_name": name,
                "calibration_dataset": str(archive),
                "calibration_format": "Numpy",
                "calibration_size": calibration_size,
            })
        if missing_archives and not args.defer_calibration:
            raise FileNotFoundError("Missing calibration archives:\n" + "\n".join(missing_archives))

        config = {
            "model_type": "ONNX",
            "npu_mode": "NPU3",
            "input": str(onnx_path),
            "output_name": f"{key}.axmodel",
            "output_dir": str(work_dir / "builds" / key),
            "target_hardware": "AX650",
            "onnx_opt": {"disable_onnx_optimization": False, "enable_onnxsim": False},
            "quant": {
                "input_configs": input_configs,
                "layer_configs": [{"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"], "data_type": "U16"}],
                "calibration_method": "MinMax",
                "enable_smooth_quant": True,
                "smooth_quant_threshold": 0.2,
                "smooth_quant_strength": 0.6,
                "conv_bias_data_type": "S32",
                "ln_scale_data_type": "FP32",
                "precision_analysis": True,
                "precision_analysis_method": "EndToEnd",
                "disable_auto_refine_scale": False,
                "transformer_opt_level": 1,
            },
            "input_processors": [{"tensor_name": "DEFAULT"}],
            "compiler": {"check": 0, "check_mode": "CheckOutput", "check_cosine_simularity": 0.98},
        }
        (config_dir / f"{key}.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        manifest_models.append({
            "model_key": key,
            "onnx_path": str(onnx_path),
            "config_path": str(config_dir / f"{key}.json"),
            "calibration_group": spec["calib"],
            "input_names": input_names,
            "input_shapes": input_shapes,
            "axmodel_name": f"{key}.axmodel",
            "calibration_ready": not missing_archives,
        })

    payload = {
        "profile": "u16_default_s32_bias_fp32_lnscale",
        "target_hardware": "AX650",
        "npu_mode": "NPU3",
        "work_dir": str(work_dir),
        "calibration_dir": str(calib_dir),
        "models": manifest_models,
    }
    (work_dir / "model_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest_models)} configs to {config_dir}")


if __name__ == "__main__":
    main()
