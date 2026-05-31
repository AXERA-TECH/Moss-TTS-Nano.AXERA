from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import onnx

import export_hf_to_tts_onnx as dynamic_export


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models" / "MOSS-TTS-Nano-100M-ONNX-static-512"
STATIC_SAFE_ONNX_FILES = {
    "moss_tts_prefill.onnx",
    "moss_tts_local_decoder.onnx",
    "moss_tts_local_fixed_sampled_frame.onnx",
}
KEPT_DYNAMIC_ONNX_FILES = {
    "moss_tts_decode_step.onnx": "KV cache sequence length grows by one frame at each autoregressive step.",
    "moss_tts_local_cached_step.onnx": "Local host-sampling cache length grows across the 16 audio channels.",
}


def run_onnxsim(model: onnx.ModelProto, model_name: str) -> onnx.ModelProto:
    """Run onnxsim to fold constants and simplify the graph (helps Pulsar2 PTQ)."""
    try:
        from onnxsim import simplify  # type: ignore[import]
        print(f"  Running onnxsim on {model_name} ...")
        simplified, ok = simplify(model)
        if ok:
            print(f"  onnxsim OK for {model_name}")
            return simplified
        else:
            print(f"  [Warning] onnxsim returned ok=False for {model_name}, keeping original")
    except Exception as exc:
        print(f"  [Warning] onnxsim failed for {model_name}: {exc}")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export static-shape MOSS-TTS-Nano TTS ONNX artifacts for board quantization."
    )
    parser.add_argument(
        "--checkpoint-path",
        required=True,
        help="Path to the local Hugging Face MOSS-TTS-Nano checkpoint directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Static ONNX output directory. Defaults to MOSS-TTS-Nano/models/MOSS-TTS-Nano-100M-ONNX-static-512.",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--sample-seq-len", type=int, default=512)
    parser.add_argument("--sample-past-len", type=int, default=24)
    parser.add_argument("--codec-dir-name", default="MOSS-Audio-Tokenizer-Nano-ONNX-static-8s")
    parser.add_argument("--disable-eager-attn", action="store_true")
    parser.add_argument("--no-onnxsim", action="store_true", help="跳过 onnxsim 优化")
    return parser.parse_args()


def _set_dim(dim: onnx.TensorShapeProto.Dimension, value: int) -> bool:
    if dim.HasField("dim_value") and dim.dim_value == int(value) and not dim.dim_param:
        return False
    dim.ClearField("dim_param")
    dim.dim_value = int(value)
    return True


def _static_dim_value(symbol: str, *, sample_seq_len: int, sample_past_len: int) -> int | None:
    if symbol == "batch":
        return 1
    if symbol == "prefill_seq":
        return sample_seq_len
    if symbol == "step_seq":
        return 1
    if symbol in {"past_seq", "local_past_seq"}:
        return sample_past_len
    if symbol in {"total_seq", "local_total_seq"}:
        return sample_past_len + 1
    if re.fullmatch(r"Castpresent_key_\d+_dim_3", symbol):
        return 64
    return None


def staticize_onnx_file(path: Path, *, sample_seq_len: int, sample_past_len: int) -> int:
    model = onnx.load_model(str(path), load_external_data=False)
    changed = 0
    value_infos = list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    for value_info in value_infos:
        tensor_type = value_info.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        for dim in tensor_type.shape.dim:
            if not dim.dim_param:
                continue
            value = _static_dim_value(
                dim.dim_param,
                sample_seq_len=sample_seq_len,
                sample_past_len=sample_past_len,
            )
            if value is None:
                raise ValueError(f"unhandled dynamic dim {dim.dim_param!r} in {path}")
            changed += _set_dim(dim, value)
    if changed:
        onnx.save_model(model, str(path))
    return changed


def annotate_static_metadata(output_dir: Path, args: argparse.Namespace) -> None:
    meta_path = output_dir / "tts_browser_onnx_meta.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["static_shapes"] = {
        "batch": 1,
        "prefill_seq": int(args.sample_seq_len),
        "local_fixed_sampled_frame_batch": 1,
        "kept_dynamic_models": KEPT_DYNAMIC_ONNX_FILES,
    }
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_static_manifest(output_dir: Path, *, codec_dir_name: str) -> None:
    template_path = REPO_ROOT / "models" / "MOSS-TTS-Nano-100M-ONNX" / "browser_poc_manifest.json"
    if not template_path.exists():
        template_path = REPO_ROOT / "MOSS-TTS-Nano-100M-ONNX" / "browser_poc_manifest.json"
    if not template_path.exists():
        return
    payload = json.loads(template_path.read_text(encoding="utf-8"))
    payload["model_files"]["tts_meta"] = "tts_browser_onnx_meta.json"
    payload["model_files"]["codec_meta"] = f"../{codec_dir_name}/codec_browser_onnx_meta.json"
    payload["model_files"]["tokenizer_model"] = "tokenizer.model"
    (output_dir / "browser_poc_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    output_dir = dynamic_export.ensure_dir(Path(args.output_dir).expanduser().resolve())
    hf_home = output_dir / ".hf_cache"
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_MODULES_CACHE", str(hf_home / "modules"))
    dynamic_export.export_tts_onnx(args, output_dir)
    total_changed = 0
    for onnx_path in sorted(output_dir.glob("*.onnx")):
        if onnx_path.name not in STATIC_SAFE_ONNX_FILES:
            continue
        total_changed += staticize_onnx_file(
            onnx_path,
            sample_seq_len=int(args.sample_seq_len),
            sample_past_len=int(args.sample_past_len),
        )
        if not args.no_onnxsim:
            model = onnx.load_model(str(onnx_path), load_external_data=False)
            model = run_onnxsim(model, onnx_path.name)
            onnx.save_model(model, str(onnx_path))
    annotate_static_metadata(output_dir, args)
    write_static_manifest(output_dir, codec_dir_name=str(args.codec_dir_name))
    print(f"Static TTS ONNX export complete: {output_dir} ({total_changed} dims fixed)")


if __name__ == "__main__":
    main()
