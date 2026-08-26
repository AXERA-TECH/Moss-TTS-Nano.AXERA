#!/usr/bin/env python3
"""Replace shape-derived Range nodes in the four-input fixed sampler.

The unrolled local decoder has a statically known prefix length at every
sampling step.  PyTorch exports those lengths as Range(0, Shape(...), 1), but
Pulsar2 cannot infer the dynamic-looking Range limit.  The 17 results are
always arange(1), arange(2), ..., arange(17), so materialize them as constants
without changing sampling semantics.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def patch_file(src: Path, dst: Path) -> None:
    model = onnx.load(str(src), load_external_data=False)
    range_nodes = [node for node in model.graph.node if node.op_type == "Range"]
    if len(range_nodes) != 17:
        raise ValueError(f"expected 17 Range nodes, found {len(range_nodes)}")

    replacement_by_name = {}
    for index, node in enumerate(range_nodes):
        if len(node.output) != 1:
            raise ValueError(f"{node.name}: expected one output")
        values = np.arange(index + 1, dtype=np.int64)
        replacement_by_name[node.name] = helper.make_node(
            "Constant",
            inputs=[],
            outputs=list(node.output),
            name=f"{node.name}_static_arange",
            value=numpy_helper.from_array(values),
        )

    patched_nodes = [
        replacement_by_name.get(node.name, node) for node in model.graph.node
    ]
    del model.graph.node[:]
    model.graph.node.extend(patched_nodes)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    onnx.checker.check_model(str(dst))
    print(f"replaced {len(range_nodes)} Range nodes: {src} -> {dst}")


def validate(src: Path, dst: Path, calibration_dir: Path, samples: int) -> None:
    import onnxruntime as ort

    source_session = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    patched_session = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    source_inputs = [item.name for item in source_session.get_inputs()]
    patched_inputs = [item.name for item in patched_session.get_inputs()]
    if source_inputs != patched_inputs:
        raise ValueError(f"input mismatch: {source_inputs} != {patched_inputs}")
    source_outputs = [item.name for item in source_session.get_outputs()]
    patched_outputs = [item.name for item in patched_session.get_outputs()]
    if source_outputs != patched_outputs:
        raise ValueError(f"output mismatch: {source_outputs} != {patched_outputs}")

    available = len(list((calibration_dir / source_inputs[0]).glob("*.npy")))
    count = min(samples, available)
    if count <= 0:
        raise ValueError(f"no validation samples under {calibration_dir}")
    for index in range(count):
        feeds = {
            name: np.load(calibration_dir / name / f"{index:05d}.npy", allow_pickle=False)
            for name in source_inputs
        }
        expected = source_session.run(None, feeds)
        actual = patched_session.run(None, feeds)
        for name, left, right in zip(source_outputs, expected, actual, strict=True):
            if not np.array_equal(left, right):
                raise AssertionError(f"sample={index} output={name} is not exact")
    print(f"exact ONNX parity passed: {count} samples, outputs={source_outputs}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-dir", type=Path, default=None)
    parser.add_argument("--validation-samples", type=int, default=96)
    args = parser.parse_args()
    src = args.input.expanduser().resolve()
    dst = args.output.expanduser().resolve()
    patch_file(src, dst)
    if args.validate_dir is not None:
        validate(
            src,
            dst,
            args.validate_dir.expanduser().resolve(),
            args.validation_samples,
        )


if __name__ == "__main__":
    main()
