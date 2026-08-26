#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import onnx


def input_shapes(path: Path) -> str:
    model = onnx.load_model(str(path), load_external_data=False)
    result: list[str] = []
    initializers = {item.name for item in model.graph.initializer}
    for item in model.graph.input:
        if item.name in initializers:
            continue
        dims: list[str] = []
        for dim in item.type.tensor_type.shape.dim:
            if not dim.HasField("dim_value"):
                raise ValueError(f"dynamic input dimension: {item.name}")
            dims.append(str(int(dim.dim_value)))
        result.append(f"{item.name}:{'x'.join(dims)}")
    return ";".join(result)


def main() -> None:
    work_dir = Path(__file__).resolve().parent
    onnx_path = (work_dir / "onnxsim" / "tts_short_256" / "moss_tts_prefill.onnx").resolve()
    calibration_dir = (work_dir / "calibration" / "prefill").resolve()
    config_dir = work_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    for name in ("input_ids", "attention_mask"):
        path = calibration_dir / f"{name}.tar.gz"
        if not path.exists():
            raise FileNotFoundError(path)
    shapes = input_shapes(onnx_path)
    if shapes != "input_ids:1x256x17;attention_mask:1x256":
        raise ValueError(f"unexpected short prefill interface: {shapes}")

    config = {
        "model_type": "ONNX",
        "npu_mode": "NPU3",
        "input": str(onnx_path),
        "output_name": "tts_prefill.axmodel",
        "output_dir": str((work_dir / "builds" / "tts_prefill").resolve()),
        "target_hardware": "AX650",
        "onnx_opt": {"disable_onnx_optimization": False, "enable_onnxsim": False},
        "quant": {
            "input_configs": [
                {
                    "tensor_name": name,
                    "calibration_dataset": str(calibration_dir / f"{name}.tar.gz"),
                    "calibration_format": "Numpy",
                    "calibration_size": 24,
                }
                for name in ("input_ids", "attention_mask")
            ],
            "layer_configs": [
                {"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"], "data_type": "U16"}
            ],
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
    config_path = config_dir / "tts_prefill.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "profile": "short_dynamic_256",
        "target_hardware": "AX650",
        "npu_mode": "NPU3",
        "onnx": str(onnx_path),
        "config": str(config_path.resolve()),
        "input_shapes": shapes,
        "calibration_dir": str(calibration_dir),
    }
    (work_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {config_path}")


if __name__ == "__main__":
    main()
