#!/usr/bin/env python3
"""Lower the sampler's INT64 Clip nodes through a small FP32 island.

Pulsar2 lowers the 16 token-sampling index clamps to S32 AxClip nodes.  The
AX650 backend then selects a 16-bit LUT implementation and rejects the 32-bit
output.  The values being clamped are counts in [0, 25], so converting them to
FP32, clamping to 24, and converting back to INT64 is exactly equivalent.
"""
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


def patch_file(src: Path, dst: Path) -> int:
    model = onnx.load(str(src), load_external_data=False)
    fp32_max_name = "sampling_index_clip_max_fp32"
    if not any(item.name == fp32_max_name for item in model.graph.initializer):
        model.graph.initializer.append(
            numpy_helper.from_array(np.asarray(24.0, dtype=np.float32), fp32_max_name)
        )

    patched_nodes = []
    replaced = 0
    for node in model.graph.node:
        # The odd Clip nodes clamp random floats.  The even Clip nodes clamp
        # ReduceSum-produced INT64 sampling indices and are the failing pattern.
        if node.op_type != "Clip" or not node.name.startswith("/Clip_"):
            patched_nodes.append(node)
            continue
        suffix = node.name.rsplit("_", 1)[-1]
        if not suffix.isdigit() or int(suffix) % 2 != 0:
            patched_nodes.append(node)
            continue
        if len(node.output) != 1:
            raise ValueError(f"{node.name}: expected one output")

        fp32_input = f"{node.output[0]}_fp32_input"
        fp32_output = f"{node.output[0]}_fp32"
        patched_nodes.extend(
            [
                helper.make_node(
                    "Cast",
                    inputs=[node.input[0]],
                    outputs=[fp32_input],
                    name=f"{node.name}_to_fp32",
                    to=TensorProto.FLOAT,
                ),
                helper.make_node(
                    "Clip",
                    inputs=[fp32_input, "", fp32_max_name],
                    outputs=[fp32_output],
                    name=f"{node.name}_fp32",
                ),
                helper.make_node(
                    "Cast",
                    inputs=[fp32_output],
                    outputs=list(node.output),
                    name=f"{node.name}_restore_int64",
                    to=TensorProto.INT64,
                ),
            ]
        )
        replaced += 1

    if replaced != 16:
        raise ValueError(f"expected 16 integer Clip nodes, found {replaced}")
    del model.graph.node[:]
    model.graph.node.extend(patched_nodes)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    onnx.checker.check_model(str(dst))
    print(f"lowered {replaced} integer Clip nodes through FP32: {src} -> {dst}")
    return replaced


def validate(src: Path, dst: Path, calibration_dir: Path, samples: int) -> None:
    import onnxruntime as ort

    source_session = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    patched_session = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    source_outputs = [item.name for item in source_session.get_outputs()]
    patched_outputs = [item.name for item in patched_session.get_outputs()]
    if source_outputs != patched_outputs:
        raise ValueError(f"output mismatch: {source_outputs} != {patched_outputs}")
    available = len(
        list((calibration_dir / source_session.get_inputs()[0].name).glob("*.npy"))
    )
    count = min(samples, available)
    if count <= 0:
        raise ValueError(f"no validation samples under {calibration_dir}")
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
    patch_file(src, dst)
    validate(src, dst, calibration_dir, args.validation_samples)


if __name__ == "__main__":
    main()
