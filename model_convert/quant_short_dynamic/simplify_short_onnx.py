#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import onnx
from onnxsim import simplify


MODEL_NAMES = (
    "moss_tts_prefill.onnx",
    "moss_tts_decode_step.onnx",
    "moss_tts_local_decoder.onnx",
    "moss_tts_local_cached_step.onnx",
    "moss_tts_local_fixed_sampled_frame.onnx",
)


def representative_input_shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    symbols = {
        "batch": 1,
        "step_seq": 1,
        "past_seq": 196,
        "local_past_seq": 24,
    }
    shapes: dict[str, list[int]] = {}
    initializers = {item.name for item in model.graph.initializer}
    for item in model.graph.input:
        if item.name in initializers:
            continue
        dims: list[int] = []
        for dim in item.type.tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(int(dim.dim_value))
            elif dim.dim_param in symbols:
                dims.append(symbols[dim.dim_param])
            else:
                raise ValueError(f"no representative size for {item.name}:{dim.dim_param}")
        shapes[item.name] = dims
    return shapes


def save_external(model: onnx.ModelProto, output: Path) -> None:
    data_name = output.with_suffix(".data").name
    data_path = output.with_suffix(".data")
    if output.exists():
        output.unlink()
    if data_path.exists():
        data_path.unlink()
    onnx.save_model(
        model,
        str(output),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
        convert_attribute=False,
    )


def main() -> None:
    work_dir = Path(__file__).resolve().parent
    convert_root = work_dir.parents[1]
    source_dir = work_dir / "onnx_export" / "tts_short_256"
    output_dir = work_dir / "onnxsim" / "tts_short_256"
    codec_link = work_dir / "onnxsim" / "codec_static_128"
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []
    for name in MODEL_NAMES:
        source = source_dir / name
        output = output_dir / name
        print(f"[onnxsim] {name}")
        model = onnx.load_model(str(source), load_external_data=True)
        has_dynamic_inputs = name in {
            "moss_tts_decode_step.onnx",
            "moss_tts_local_cached_step.onnx",
        }
        input_shapes = representative_input_shapes(model) if has_dynamic_inputs else None
        simplified, ok = simplify(
            model,
            input_shapes=input_shapes,
            dynamic_input_shape=has_dynamic_inputs,
        )
        if not ok:
            raise RuntimeError(f"onnxsim validation failed: {source}")
        onnx.checker.check_model(simplified, full_check=False)
        save_external(simplified, output)
        checked = onnx.load_model(str(output), load_external_data=False)
        results.append({
            "model": name,
            "nodes_before": len(model.graph.node),
            "nodes_after": len(checked.graph.node),
            "onnxsim_check": True,
            "output": str(output),
            "external_data": str(output.with_suffix(".data")),
        })

    for name in ("tokenizer.model", "tts_browser_onnx_meta.json"):
        shutil.copy2(source_dir / name, output_dir / name)
    browser_manifest = json.loads(
        (convert_root / "configs" / "browser_poc_manifest.json").read_text(encoding="utf-8")
    )
    browser_manifest["model_files"]["tts_meta"] = "tts_browser_onnx_meta.json"
    browser_manifest["model_files"]["codec_meta"] = "../codec_static_128/codec_browser_onnx_meta.json"
    browser_manifest["model_files"]["tokenizer_model"] = "tokenizer.model"
    (output_dir / "browser_poc_manifest.json").write_text(
        json.dumps(browser_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    tts_meta_path = output_dir / "tts_browser_onnx_meta.json"
    tts_meta = json.loads(tts_meta_path.read_text(encoding="utf-8"))
    tts_meta["external_data_files"] = {
        name: [Path(name).with_suffix(".data").name] for name in MODEL_NAMES
    }
    tts_meta.setdefault("static_shapes", {})["prefill_seq"] = 256
    tts_meta["static_shapes"]["kept_dynamic_models"] = {
        "moss_tts_decode_step.onnx": "dynamic KV sequence",
        "moss_tts_local_cached_step.onnx": "dynamic local KV sequence",
    }
    tts_meta_path.write_text(json.dumps(tts_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    codec_target = work_dir.parent / "quant_v2_u16" / "onnx_export" / "codec_static"
    if codec_link.is_symlink() or codec_link.exists():
        if codec_link.is_symlink() and codec_link.resolve() == codec_target.resolve():
            pass
        else:
            raise FileExistsError(f"unexpected codec path already exists: {codec_link}")
    else:
        os.symlink(os.path.relpath(codec_target, codec_link.parent), codec_link, target_is_directory=True)

    report = work_dir / "reports" / "onnxsim_report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
