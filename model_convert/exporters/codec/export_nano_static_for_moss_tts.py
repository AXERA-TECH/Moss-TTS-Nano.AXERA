from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "models" / "static-codec"
_DEFAULT_HF_HOME = DEFAULT_OUTPUT_DIR / ".hf_cache"
os.environ.setdefault("HF_HOME", str(_DEFAULT_HF_HOME))
os.environ.setdefault("HF_MODULES_CACHE", str(_DEFAULT_HF_HOME / "modules"))

import onnx
import torch
from transformers import AutoModel

import export_nano_streaming_for_moss_tts as dynamic_export


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export static-shape MOSS-Audio-Tokenizer-Nano ONNX artifacts for MOSS-TTS board quantization."
    )
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Static ONNX output directory. Defaults to MOSS-TTS-Nano/models/MOSS-Audio-Tokenizer-Nano-ONNX-static-8s.",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--sample-seconds", type=float, default=8.0)
    parser.add_argument("--decode-code-len", type=int, default=128)
    parser.add_argument("--decode-step-code-len", type=int, default=4)
    return parser.parse_args()


def _encoder_sample_len(model: torch.nn.Module, sample_seconds: float) -> int:
    sample_rate = int(model.sampling_rate)
    downsample_rate = int(model.downsample_rate)
    sample_len = max(downsample_rate, int(sample_rate * sample_seconds))
    return sample_len - (sample_len % downsample_rate) + downsample_rate


def export_encoder_static(model: torch.nn.Module, output_path: Path, opset: int, sample_seconds: float) -> int:
    sample_len = _encoder_sample_len(model, sample_seconds)
    waveform = torch.randn(1, int(model.config.number_channels), sample_len, dtype=torch.float32)
    input_lengths = torch.tensor([sample_len], dtype=torch.int32)
    torch.onnx.export(
        dynamic_export.MossTtsCodecEncoder(model).eval(),
        (waveform, input_lengths),
        str(output_path),
        input_names=["waveform", "input_lengths"],
        output_names=["audio_codes", "audio_code_lengths"],
        dynamic_axes={},
        opset_version=opset,
        dynamo=False,
    )
    return sample_len


def export_decoder_static(model: torch.nn.Module, output_path: Path, opset: int, code_len: int) -> None:
    num_quantizers = int(model.config.quantizer_kwargs["num_quantizers"])
    audio_codes = torch.randint(0, 1024, (1, int(code_len), num_quantizers), dtype=torch.int32)
    audio_code_lengths = torch.tensor([int(code_len)], dtype=torch.int32)
    torch.onnx.export(
        dynamic_export.MossTtsCodecDecoder(model).eval(),
        (audio_codes, audio_code_lengths),
        str(output_path),
        input_names=["audio_codes", "audio_code_lengths"],
        output_names=["audio", "audio_lengths"],
        dynamic_axes={},
        opset_version=opset,
        dynamo=False,
    )


def export_streaming_decoder_static(
    model: torch.nn.Module,
    output_path: Path,
    opset: int,
    code_len: int,
) -> tuple[list[dict], list[dict]]:
    wrapper = dynamic_export.MossTtsCodecStreamingDecoder(model).eval()
    dummy_inputs, input_names, output_names, _dynamic_axes = dynamic_export.make_streaming_dummy_inputs(wrapper)
    num_quantizers = int(wrapper.model.config.quantizer_kwargs["num_quantizers"])
    static_inputs = list(dummy_inputs)
    static_inputs[0] = torch.randint(0, 1024, (1, int(code_len), num_quantizers), dtype=torch.int32)
    static_inputs[1] = torch.tensor([int(code_len)], dtype=torch.int32)
    torch.onnx.export(
        wrapper,
        tuple(static_inputs),
        str(output_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes={},
        opset_version=opset,
        dynamo=False,
    )
    transformer_specs = [{k: v for k, v in spec.items() if k != "module"} for spec in wrapper.transformer_specs]
    attention_specs = [{k: v for k, v in spec.items() if k != "module"} for spec in wrapper.attention_specs]
    return transformer_specs, attention_specs


def _set_static_dim(dim: onnx.TensorShapeProto.Dimension, value: int) -> int:
    if dim.HasField("dim_value") and dim.dim_value == int(value) and not dim.dim_param:
        return 0
    dim.ClearField("dim_param")
    dim.dim_value = int(value)
    return 1


def _context_by_output_symbol(model: onnx.ModelProto) -> dict[str, int]:
    result: dict[str, int] = {}
    for value_info in model.graph.input:
        dims = value_info.type.tensor_type.shape.dim
        if value_info.name.startswith(("attn_cached_keys_", "attn_cached_values_")) and len(dims) >= 3:
            index = value_info.name.rsplit("_", 1)[-1]
            if dims[2].HasField("dim_value"):
                result[f"Sliceattn_cached_keys_out_{index}_dim_2"] = int(dims[2].dim_value)
                result[f"Sliceattn_cached_values_out_{index}_dim_2"] = int(dims[2].dim_value)
        if value_info.name.startswith("attn_cached_positions_") and len(dims) >= 2:
            index = value_info.name.rsplit("_", 1)[-1]
            if dims[1].HasField("dim_value"):
                result[f"Castattn_cached_positions_out_{index}_dim_1"] = int(dims[1].dim_value)
    return result


def force_static_shape_metadata(
    path: Path,
    *,
    channels: int,
    code_len: int,
    audio_len: int,
    waveform_len: int,
) -> int:
    model = onnx.load_model(str(path), load_external_data=False)
    contexts = _context_by_output_symbol(model)
    changed = 0
    value_infos = list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    for value_info in value_infos:
        tensor_type = value_info.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        for dim in tensor_type.shape.dim:
            if not dim.dim_param:
                continue
            symbol = dim.dim_param
            if symbol == "batch":
                changed += _set_static_dim(dim, 1)
            elif symbol == "waveform_length":
                changed += _set_static_dim(dim, waveform_len)
            elif symbol == "code_length":
                changed += _set_static_dim(dim, code_len)
            elif symbol == "audio_length":
                changed += _set_static_dim(dim, audio_len)
            elif symbol in {"Castaudio_dim_0", "Castaudio_dim_1"}:
                changed += _set_static_dim(dim, 1 if symbol.endswith("_0") else channels)
            elif symbol in contexts:
                changed += _set_static_dim(dim, contexts[symbol])
            else:
                raise ValueError(f"unhandled dynamic dim {symbol!r} in {path}")
    if changed:
        onnx.save_model(model, str(path))
    return changed


def annotate_static_metadata(output_dir: Path, args: argparse.Namespace, model: torch.nn.Module, sample_len: int) -> None:
    meta_path = output_dir / "codec_browser_onnx_meta.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    downsample_rate = int(model.downsample_rate)
    payload["static_shapes"] = {
        "batch": 1,
        "channels": int(model.config.number_channels),
        "waveform_length": int(sample_len),
        "encode_code_length": int(sample_len // downsample_rate),
        "decode_code_length": int(args.decode_code_len),
        "decode_audio_length": int(args.decode_code_len) * downsample_rate,
        "decode_step_code_length": int(args.decode_step_code_len),
        "decode_step_audio_length": int(args.decode_step_code_len) * downsample_rate,
    }
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_home = output_dir / ".hf_cache"
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_MODULES_CACHE"] = str(hf_home / "modules")

    model = AutoModel.from_pretrained(str(checkpoint_path), trust_remote_code=True).eval()
    if hasattr(model, "set_attention_implementation"):
        model.set_attention_implementation("sdpa")
    if hasattr(model, "set_compute_dtype"):
        model.set_compute_dtype("fp32")

    encode_path = output_dir / "moss_audio_tokenizer_encode.onnx"
    decode_full_path = output_dir / "moss_audio_tokenizer_decode_full.onnx"
    decode_step_path = output_dir / "moss_audio_tokenizer_decode_step.onnx"

    sample_len = export_encoder_static(model, encode_path, int(args.opset), float(args.sample_seconds))
    export_decoder_static(model, decode_full_path, int(args.opset), int(args.decode_code_len))
    transformer_specs, attention_specs = export_streaming_decoder_static(
        model,
        decode_step_path,
        int(args.opset),
        int(args.decode_step_code_len),
    )
    dynamic_export.externalize_onnx(encode_path, "moss_audio_tokenizer_encode.data")
    dynamic_export.externalize_onnx(decode_full_path, "moss_audio_tokenizer_decode_shared.data")
    shutil.copy2(output_dir / "moss_audio_tokenizer_decode_shared.data", output_dir / "moss_audio_tokenizer_decode_step.data")
    dynamic_export.write_meta(output_dir, checkpoint_path, int(args.opset), model, transformer_specs, attention_specs)

    channels = int(model.config.number_channels)
    downsample_rate = int(model.downsample_rate)
    changed = 0
    changed += force_static_shape_metadata(
        encode_path,
        channels=channels,
        code_len=sample_len // downsample_rate,
        audio_len=sample_len,
        waveform_len=sample_len,
    )
    changed += force_static_shape_metadata(
        decode_full_path,
        channels=channels,
        code_len=int(args.decode_code_len),
        audio_len=int(args.decode_code_len) * downsample_rate,
        waveform_len=sample_len,
    )
    changed += force_static_shape_metadata(
        decode_step_path,
        channels=channels,
        code_len=int(args.decode_step_code_len),
        audio_len=int(args.decode_step_code_len) * downsample_rate,
        waveform_len=sample_len,
    )
    annotate_static_metadata(output_dir, args, model, sample_len)
    print(f"Static MOSS-TTS codec ONNX export complete: {output_dir} ({changed} dims fixed)")


if __name__ == "__main__":
    main()
