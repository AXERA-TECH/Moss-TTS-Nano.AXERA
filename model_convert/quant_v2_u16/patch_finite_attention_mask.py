#!/usr/bin/env python3
"""Replace extreme finite attention-mask values with a U16-friendly value."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--mask-value", type=np.float32, default=np.float32(-10000.0))
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    model = onnx.load(input_path, load_external_data=True)
    patched: list[str] = []
    for initializer in model.graph.initializer:
        value = numpy_helper.to_array(initializer)
        if not np.issubdtype(value.dtype, np.floating):
            continue
        if np.any(value < np.float32(-1.0e30)):
            finite = np.where(value < np.float32(-1.0e30), args.mask_value, value).astype(value.dtype)
            initializer.CopyFrom(numpy_helper.from_array(finite, initializer.name))
            patched.append(initializer.name)

    if not patched:
        raise ValueError(f"No extreme finite attention-mask initializer found in {input_path}")
    onnx.checker.check_model(model, full_check=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(
        model,
        output_path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=output_path.with_suffix(".data").name,
        size_threshold=1024,
        convert_attribute=False,
    )
    print(f"Patched {patched} -> {output_path}")


if __name__ == "__main__":
    main()
