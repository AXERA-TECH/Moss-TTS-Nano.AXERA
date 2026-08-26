#!/usr/bin/env python3
"""Materialize every Reshape target shape in a fixed-input ONNX graph."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def calibration_feed(session, calibration_dir: Path, index: int) -> dict[str, np.ndarray]:
    return {
        item.name: np.load(
            calibration_dir / item.name / f"{index:05d}.npy", allow_pickle=False
        )
        for item in session.get_inputs()
    }


def patch_file(src: Path, dst: Path, calibration_dir: Path) -> int:
    import onnxruntime as ort

    probe = onnx.load(str(src), load_external_data=False)
    shape_names: list[str] = []
    seen = {item.name for item in probe.graph.output}
    for node in probe.graph.node:
        if node.op_type != "Reshape" or len(node.input) < 2:
            continue
        shape_name = node.input[1]
        if shape_name not in seen:
            seen.add(shape_name)
            shape_names.append(shape_name)
            probe.graph.output.append(
                helper.make_tensor_value_info(shape_name, TensorProto.INT64, None)
            )

    probe_path = src.parent / f".{src.stem}_shape_probe.onnx"
    onnx.save(probe, str(probe_path))
    probe_session = ort.InferenceSession(
        str(probe_path), providers=["CPUExecutionProvider"]
    )
    feed = calibration_feed(probe_session, calibration_dir, 0)
    output_names = [item.name for item in probe_session.get_outputs()]
    output_values = probe_session.run(shape_names, feed)
    shape_values = {
        name: np.asarray(value, dtype=np.int64).reshape(-1)
        for name, value in zip(shape_names, output_values, strict=True)
    }
    del probe_session

    model = onnx.load(str(src), load_external_data=False)
    replaced = 0
    for index, node in enumerate(model.graph.node):
        if node.op_type != "Reshape" or len(node.input) < 2:
            continue
        value = shape_values[node.input[1]]
        initializer_name = f"static_reshape_shape_{index}"
        model.graph.initializer.append(
            numpy_helper.from_array(value, name=initializer_name)
        )
        node.input[1] = initializer_name
        replaced += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    onnx.checker.check_model(str(dst))
    print(f"materialized {replaced} Reshape target shapes: {src} -> {dst}")
    return replaced


def validate(src: Path, dst: Path, calibration_dir: Path, samples: int) -> None:
    import onnxruntime as ort

    source_session = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    patched_session = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    source_outputs = [item.name for item in source_session.get_outputs()]
    patched_outputs = [item.name for item in patched_session.get_outputs()]
    if source_outputs != patched_outputs:
        raise ValueError(f"output mismatch: {source_outputs} != {patched_outputs}")
    available = len(list((calibration_dir / source_session.get_inputs()[0].name).glob("*.npy")))
    count = min(samples, available)
    for index in range(count):
        feed = calibration_feed(source_session, calibration_dir, index)
        expected = source_session.run(None, feed)
        actual = patched_session.run(None, feed)
        for name, left, right in zip(source_outputs, expected, actual, strict=True):
            if not np.array_equal(left, right):
                raise AssertionError(f"sample={index} output={name} is not exact")
    print(f"exact ONNX parity passed: {count} samples, outputs={source_outputs}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--validation-samples", type=int, default=96)
    args = parser.parse_args()
    src = args.input.expanduser().resolve()
    dst = args.output.expanduser().resolve()
    calibration_dir = args.calibration_dir.expanduser().resolve()
    patch_file(src, dst, calibration_dir)
    validate(src, dst, calibration_dir, args.validation_samples)


if __name__ == "__main__":
    main()
