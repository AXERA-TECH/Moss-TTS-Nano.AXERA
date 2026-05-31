from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path = [
    path_value
    for path_value in sys.path
    if path_value and Path(path_value).resolve() not in {SCRIPT_DIR, REPO_DIR}
]

import onnx
import torch
from onnx import external_data_helper
from transformers import AutoModel


DECODER_STREAMING_INDICES = (1, 3, 5, 7)


class MossTtsCodecEncoder(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model
        self.num_quantizers = int(model.config.quantizer_kwargs["num_quantizers"])

    def forward(self, waveform: torch.Tensor, input_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model._encode_frame(
            waveform,
            input_lengths.to(torch.long),
            n_quantizers=self.num_quantizers,
        )
        return output.audio_codes.permute(1, 2, 0).to(torch.int32), output.audio_codes_lengths.to(torch.int32)


class MossTtsCodecDecoder(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, audio_codes: torch.Tensor, audio_code_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes = audio_codes.to(torch.long).permute(2, 0, 1).contiguous()
        output = self.model._decode_frame(codes, audio_code_lengths.to(torch.long))
        return output.audio.float(), output.audio_lengths.to(torch.int32)


def collect_streaming_specs(model: torch.nn.Module) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    transformer_specs: list[dict[str, Any]] = []
    attention_specs: list[dict[str, Any]] = []
    attention_index = 0
    for transformer_index, decoder_index in enumerate(DECODER_STREAMING_INDICES):
        decoder_module = model.decoder[decoder_index]
        transformer = decoder_module.transformer
        transformer_specs.append(
            {
                "index": transformer_index,
                "decoder_index": decoder_index,
                "module": transformer,
                "input_name": f"transformer_offset_{transformer_index}",
                "output_name": f"transformer_offset_out_{transformer_index}",
                "shape": [1],
                "dtype": "int32",
            }
        )
        for layer_index, layer in enumerate(transformer.layers):
            attn = layer.self_attn
            context = int(attn.context)
            num_heads = int(attn.num_heads)
            head_dim = int(attn.embed_dim // attn.num_heads)
            attention_specs.append(
                {
                    "index": attention_index,
                    "decoder_index": decoder_index,
                    "layer_index": layer_index,
                    "module": attn,
                    "context": context,
                    "num_heads": num_heads,
                    "head_dim": head_dim,
                    "offset_input_name": f"attn_offset_{attention_index}",
                    "offset_output_name": f"attn_offset_out_{attention_index}",
                    "cached_keys_input_name": f"attn_cached_keys_{attention_index}",
                    "cached_keys_output_name": f"attn_cached_keys_out_{attention_index}",
                    "cached_values_input_name": f"attn_cached_values_{attention_index}",
                    "cached_values_output_name": f"attn_cached_values_out_{attention_index}",
                    "cached_positions_input_name": f"attn_cached_positions_{attention_index}",
                    "cached_positions_output_name": f"attn_cached_positions_out_{attention_index}",
                    "offset_shape": [1],
                    "cache_shape": [1, num_heads, context, head_dim],
                    "positions_shape": [1, context],
                    "cache_dtype": "float32",
                    "positions_dtype": "int32",
                }
            )
            attention_index += 1
    return transformer_specs, attention_specs


def start_decoder_streaming(model: torch.nn.Module) -> None:
    for decoder_module in model.decoder:
        for module in decoder_module.modules():
            if hasattr(module, "_init_streaming_state"):
                module._streaming_state = module._init_streaming_state(1)


class MossTtsCodecStreamingDecoder(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model
        start_decoder_streaming(self.model)
        self.transformer_specs, self.attention_specs = collect_streaming_specs(self.model)

    def forward(self, audio_codes: torch.Tensor, audio_code_lengths: torch.Tensor, *state_inputs: torch.Tensor):
        idx = 0
        one = torch.ones(1, dtype=torch.bool, device=audio_codes.device)
        for spec in self.transformer_specs:
            state = spec["module"]._streaming_state
            state.exec_mask = one
            state.offsets = state_inputs[idx].to(torch.long)
            idx += 1
        for spec in self.attention_specs:
            state = spec["module"]._streaming_state
            state.exec_mask = one
            state.offset = state_inputs[idx].to(torch.long)
            state.cached_keys = state_inputs[idx + 1].to(torch.float32)
            state.cached_values = state_inputs[idx + 2].to(torch.float32)
            state.cached_positions = state_inputs[idx + 3].to(torch.long)
            idx += 4

        codes = audio_codes.to(torch.long).permute(2, 0, 1).contiguous()
        output = self.model._decode_frame(codes, audio_code_lengths.to(torch.long))
        outputs: list[torch.Tensor] = [output.audio.float(), output.audio_lengths.to(torch.int32)]
        for spec in self.transformer_specs:
            outputs.append(spec["module"]._streaming_state.offsets.to(torch.int32))
        for spec in self.attention_specs:
            state = spec["module"]._streaming_state
            outputs.extend(
                [
                    state.offset.to(torch.int32),
                    state.cached_keys.to(torch.float32),
                    state.cached_values.to(torch.float32),
                    state.cached_positions.to(torch.int32),
                ]
            )
        return tuple(outputs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MOSS-Audio-Tokenizer-Nano with streaming decode_step.")
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--sample-seconds", type=float, default=0.8)
    return parser.parse_args()


def externalize_onnx(onnx_path: Path, data_name: str) -> None:
    model = onnx.load_model(str(onnx_path), load_external_data=True)
    data_path = onnx_path.with_name(data_name)
    temp_path = onnx_path.with_suffix(".onnx.tmp")
    if data_path.exists():
        data_path.unlink()
    external_data_helper.convert_model_to_external_data(
        model,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    onnx.save_model(model, str(temp_path))
    temp_path.replace(onnx_path)


def export_encoder(model: torch.nn.Module, output_path: Path, opset: int, sample_seconds: float) -> None:
    sample_rate = int(model.sampling_rate)
    downsample_rate = int(model.downsample_rate)
    sample_len = max(downsample_rate, int(sample_rate * sample_seconds))
    sample_len = sample_len - (sample_len % downsample_rate) + downsample_rate
    waveform = torch.randn(1, int(model.config.number_channels), sample_len, dtype=torch.float32)
    input_lengths = torch.tensor([sample_len], dtype=torch.int32)
    torch.onnx.export(
        MossTtsCodecEncoder(model).eval(),
        (waveform, input_lengths),
        str(output_path),
        input_names=["waveform", "input_lengths"],
        output_names=["audio_codes", "audio_code_lengths"],
        dynamic_axes={
            "waveform": {0: "batch", 2: "waveform_length"},
            "input_lengths": {0: "batch"},
            "audio_codes": {0: "batch", 1: "code_length"},
            "audio_code_lengths": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )


def export_decoder(model: torch.nn.Module, output_path: Path, opset: int) -> None:
    num_quantizers = int(model.config.quantizer_kwargs["num_quantizers"])
    audio_codes = torch.randint(0, 1024, (1, 10, num_quantizers), dtype=torch.int32)
    audio_code_lengths = torch.tensor([10], dtype=torch.int32)
    torch.onnx.export(
        MossTtsCodecDecoder(model).eval(),
        (audio_codes, audio_code_lengths),
        str(output_path),
        input_names=["audio_codes", "audio_code_lengths"],
        output_names=["audio", "audio_lengths"],
        dynamic_axes={
            "audio_codes": {0: "batch", 1: "code_length"},
            "audio_code_lengths": {0: "batch"},
            "audio": {0: "batch", 2: "audio_length"},
            "audio_lengths": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )


def make_streaming_dummy_inputs(wrapper: MossTtsCodecStreamingDecoder) -> tuple[tuple[torch.Tensor, ...], list[str], list[str], dict[str, dict[int, str]]]:
    num_quantizers = int(wrapper.model.config.quantizer_kwargs["num_quantizers"])
    audio_codes = torch.randint(0, 1024, (1, 4, num_quantizers), dtype=torch.int32)
    audio_code_lengths = torch.tensor([4], dtype=torch.int32)
    inputs: list[torch.Tensor] = [audio_codes, audio_code_lengths]
    input_names = ["audio_codes", "audio_code_lengths"]
    output_names = ["audio", "audio_lengths"]
    dynamic_axes: dict[str, dict[int, str]] = {
        "audio_codes": {1: "code_length"},
        "audio": {2: "audio_length"},
    }
    for spec in wrapper.transformer_specs:
        input_names.append(spec["input_name"])
        output_names.append(spec["output_name"])
        inputs.append(torch.zeros(tuple(spec["shape"]), dtype=torch.int32))
    for spec in wrapper.attention_specs:
        input_names.extend(
            [
                spec["offset_input_name"],
                spec["cached_keys_input_name"],
                spec["cached_values_input_name"],
                spec["cached_positions_input_name"],
            ]
        )
        output_names.extend(
            [
                spec["offset_output_name"],
                spec["cached_keys_output_name"],
                spec["cached_values_output_name"],
                spec["cached_positions_output_name"],
            ]
        )
        inputs.extend(
            [
                torch.zeros(tuple(spec["offset_shape"]), dtype=torch.int32),
                torch.zeros(tuple(spec["cache_shape"]), dtype=torch.float32),
                torch.zeros(tuple(spec["cache_shape"]), dtype=torch.float32),
                torch.full(tuple(spec["positions_shape"]), -1, dtype=torch.int32),
            ]
        )
    return tuple(inputs), input_names, output_names, dynamic_axes


def export_streaming_decoder(model: torch.nn.Module, output_path: Path, opset: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    wrapper = MossTtsCodecStreamingDecoder(model).eval()
    dummy_inputs, input_names, output_names, dynamic_axes = make_streaming_dummy_inputs(wrapper)
    torch.onnx.export(
        wrapper,
        dummy_inputs,
        str(output_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        dynamo=False,
    )
    transformer_specs = [{k: v for k, v in spec.items() if k != "module"} for spec in wrapper.transformer_specs]
    attention_specs = [{k: v for k, v in spec.items() if k != "module"} for spec in wrapper.attention_specs]
    return transformer_specs, attention_specs


def write_meta(
    output_dir: Path,
    checkpoint_path: Path,
    opset: int,
    model: torch.nn.Module,
    transformer_specs: list[dict[str, Any]],
    attention_specs: list[dict[str, Any]],
) -> None:
    decode_step_inputs = ["audio_codes", "audio_code_lengths"]
    decode_step_outputs = ["audio", "audio_lengths"]
    for spec in transformer_specs:
        decode_step_inputs.append(spec["input_name"])
        decode_step_outputs.append(spec["output_name"])
    for spec in attention_specs:
        decode_step_inputs.extend(
            [
                spec["offset_input_name"],
                spec["cached_keys_input_name"],
                spec["cached_values_input_name"],
                spec["cached_positions_input_name"],
            ]
        )
        decode_step_outputs.extend(
            [
                spec["offset_output_name"],
                spec["cached_keys_output_name"],
                spec["cached_values_output_name"],
                spec["cached_positions_output_name"],
            ]
        )
    payload = {
        "format_version": 2,
        "checkpoint_path": str(checkpoint_path),
        "files": {
            "encode": "moss_audio_tokenizer_encode.onnx",
            "decode_full": "moss_audio_tokenizer_decode_full.onnx",
            "decode_step": "moss_audio_tokenizer_decode_step.onnx",
        },
        "external_data_files": {
            "moss_audio_tokenizer_encode.onnx": ["moss_audio_tokenizer_encode.data"],
            "moss_audio_tokenizer_decode_full.onnx": ["moss_audio_tokenizer_decode_shared.data"],
            "moss_audio_tokenizer_decode_step.onnx": ["moss_audio_tokenizer_decode_shared.data"],
        },
        "codec_config": {
            "sample_rate": int(model.sampling_rate),
            "channels": int(model.config.number_channels),
            "downsample_rate": int(model.downsample_rate),
            "num_quantizers": int(model.config.quantizer_kwargs["num_quantizers"]),
            "pad_reference_audio_to_downsample_rate": True,
        },
        "onnx": {
            "opset": int(opset),
            "encode_input_names": ["waveform", "input_lengths"],
            "encode_output_names": ["audio_codes", "audio_code_lengths"],
            "decode_input_names": ["audio_codes", "audio_code_lengths"],
            "decode_output_names": ["audio", "audio_lengths"],
            "decode_step_input_names": decode_step_inputs,
            "decode_step_output_names": decode_step_outputs,
        },
        "streaming_decode": {
            "batch_size": 1,
            "transformer_offsets": transformer_specs,
            "attention_caches": attention_specs,
        },
    }
    (output_dir / "codec_browser_onnx_meta.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(str(checkpoint_path), trust_remote_code=True).eval()
    if hasattr(model, "set_attention_implementation"):
        model.set_attention_implementation("sdpa")
    if hasattr(model, "set_compute_dtype"):
        model.set_compute_dtype("fp32")

    encode_path = output_dir / "moss_audio_tokenizer_encode.onnx"
    decode_full_path = output_dir / "moss_audio_tokenizer_decode_full.onnx"
    decode_step_path = output_dir / "moss_audio_tokenizer_decode_step.onnx"

    export_encoder(model, encode_path, args.opset, args.sample_seconds)
    export_decoder(model, decode_full_path, args.opset)
    transformer_specs, attention_specs = export_streaming_decoder(model, decode_step_path, args.opset)
    externalize_onnx(encode_path, "moss_audio_tokenizer_encode.data")
    externalize_onnx(decode_full_path, "moss_audio_tokenizer_decode_shared.data")
    # Keep decode_step self-contained for now; sharing decode external data exactly like the official
    # package is a packaging optimization, not required by the runtime.
    shutil.copy2(output_dir / "moss_audio_tokenizer_decode_shared.data", output_dir / "moss_audio_tokenizer_decode_step.data")
    write_meta(output_dir, checkpoint_path, args.opset, model, transformer_specs, attention_specs)
    print(f"MOSS-TTS streaming codec ONNX export complete: {output_dir}")


if __name__ == "__main__":
    main()
