#!/usr/bin/env python3
"""Quantize only constant-weight decoder MatMul nodes with ONNX Runtime PTQ."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


WORK_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = WORK_DIR / "onnx" / "fp32_newkv" / "moss_tts_decode_step.onnx"
DEFAULT_CALIBRATION = WORK_DIR / "calibration"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class NpzCalibrationReader(CalibrationDataReader):
    def __init__(self, calibration_dir: Path, limit: int = 0) -> None:
        manifest = json.loads(
            (calibration_dir / "calibration_manifest.json").read_text(encoding="utf-8")
        )
        records = list(manifest["feeds"])
        if limit > 0:
            records = records[:limit]
        self.paths = [calibration_dir / item["file"] for item in records]
        self.index = 0

    def get_next(self):
        if self.index >= len(self.paths):
            return None
        path = self.paths[self.index]
        self.index += 1
        with np.load(path, allow_pickle=False) as archive:
            return {
                name: np.ascontiguousarray(archive[name]) for name in archive.files
            }

    def rewind(self) -> None:
        self.index = 0


def weighted_matmuls(model_path: Path) -> list[str]:
    model = onnx.load_model(str(model_path), load_external_data=False)
    initializers = {item.name for item in model.graph.initializer}
    selected = []
    for node in model.graph.node:
        if node.op_type == "MatMul" and any(name in initializers for name in node.input):
            if not node.name:
                raise ValueError("weighted MatMul without a stable node name")
            selected.append(node.name)
    if len(selected) != 48:
        raise ValueError(f"expected 48 weighted MatMul nodes, found {len(selected)}")
    return selected


def copy_package(source_dir: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for source in source_dir.iterdir():
        if source.name.startswith("moss_tts_decode_step"):
            continue
        target = destination / source.name
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(os.path.relpath(source, destination), target)


def external_files(model_path: Path) -> list[Path]:
    model = onnx.load_model(str(model_path), load_external_data=False)
    locations = set()
    for initializer in model.graph.initializer:
        for item in initializer.external_data:
            if item.key == "location":
                locations.add(item.value)
    return [model_path.parent / location for location in sorted(locations)]


def update_metadata(package_dir: Path, quant_format: str) -> None:
    meta_path = package_dir / "tts_browser_onnx_meta.json"
    if meta_path.is_symlink():
        payload = json.loads(meta_path.resolve().read_text(encoding="utf-8"))
        meta_path.unlink()
    else:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["ort_quantization"] = {
        "format": quant_format,
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "weight_per_channel": True,
        "quantized_scope": "48 constant-weight Linear MatMul nodes only",
        "kv_io": "FP32",
        "attention_qk_av": "FP32",
    }
    meta_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--calibration-dir", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--formats", nargs="+", choices=("qdq", "qoperator"), default=("qdq", "qoperator"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    calibration_dir = args.calibration_dir.expanduser().resolve()
    selected_nodes = weighted_matmuls(model_path)
    results: dict[str, object] = {}

    for name in args.formats:
        package_dir = WORK_DIR / "onnx" / f"int8_{name}"
        if package_dir.exists():
            if not args.force:
                raise FileExistsError(f"refusing to overwrite {package_dir}; use --force")
            shutil.rmtree(package_dir)
        copy_package(model_path.parent, package_dir)
        output_path = package_dir / "moss_tts_decode_step.onnx"
        reader = NpzCalibrationReader(calibration_dir, args.limit)
        quant_format = QuantFormat.QDQ if name == "qdq" else QuantFormat.QOperator
        started = time.perf_counter()
        quantize_static(
            model_input=model_path,
            model_output=output_path,
            calibration_data_reader=reader,
            quant_format=quant_format,
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            reduce_range=False,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            nodes_to_quantize=selected_nodes,
            use_external_data_format=True,
            calibrate_method=CalibrationMethod.MinMax,
            calibration_providers=["CPUExecutionProvider"],
            extra_options={
                "ActivationSymmetric": False,
                "WeightSymmetric": True,
                "DedicatedQDQPair": True,
            },
        )
        quantize_sec = time.perf_counter() - started
        update_metadata(package_dir, name)
        model = onnx.load_model(str(output_path), load_external_data=False)
        onnx.checker.check_model(str(output_path), full_check=False)
        operators = Counter(node.op_type for node in model.graph.node)
        data_files = external_files(output_path)
        results[name] = {
            "model": str(output_path),
            "onnx_sha256": sha256(output_path),
            "onnx_bytes": output_path.stat().st_size,
            "external_data": [
                {
                    "path": str(path),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                }
                for path in data_files
            ],
            "total_bytes": output_path.stat().st_size
            + sum(path.stat().st_size for path in data_files),
            "quantize_s": quantize_sec,
            "operators": dict(sorted(operators.items())),
        }
        print(
            f"[{name}] quantize={quantize_sec:.1f}s "
            f"size={results[name]['total_bytes'] / 1048576:.1f}MiB "
            f"Q={operators.get('QuantizeLinear', 0)} DQ={operators.get('DequantizeLinear', 0)} "
            f"QLinearMatMul={operators.get('QLinearMatMul', 0)}"
        )

    manifest = {
        "kind": "moss_tts_ort_static320_int8_ptq",
        "source_model": str(model_path),
        "source_sha256": sha256(model_path),
        "calibration_manifest": str(calibration_dir / "calibration_manifest.json"),
        "calibration_feed_count": len(
            json.loads(
                (calibration_dir / "calibration_manifest.json").read_text(encoding="utf-8")
            )["feeds"]
        ),
        "calibration_limit": args.limit,
        "selected_node_count": len(selected_nodes),
        "selected_nodes": selected_nodes,
        "results": results,
    }
    manifest_path = WORK_DIR / "reports" / "int8_quantization.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
