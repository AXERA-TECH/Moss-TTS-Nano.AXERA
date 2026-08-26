#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def unique_name(base: str, used: set[str]) -> str:
    name = base
    index = 0
    while name in used:
        index += 1
        name = f"{base}_{index}"
    used.add(name)
    return name


def save_external(model: onnx.ModelProto, path: Path) -> None:
    temp_path = path.with_name(path.stem + ".patched.onnx")
    temp_data = temp_path.with_suffix(".data")
    final_data = path.with_suffix(".data")
    for item in (temp_path, temp_data):
        if item.exists():
            item.unlink()
    onnx.save_model(
        model,
        str(temp_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=temp_data.name,
        size_threshold=1024,
        convert_attribute=False,
    )
    path.unlink()
    final_data.unlink()
    temp_path.replace(path)
    temp_data.replace(final_data)
    metadata = onnx.load_model(str(path), load_external_data=False)
    for initializer in metadata.graph.initializer:
        for entry in initializer.external_data:
            if entry.key == "location" and entry.value == temp_data.name:
                entry.value = final_data.name
    onnx.save_model(metadata, str(path))


def main() -> None:
    work_dir = Path(__file__).resolve().parent
    path = work_dir / "onnxsim" / "tts_short_256" / "moss_tts_prefill.onnx"
    model = onnx.load_model(str(path), load_external_data=True)
    used = {name for node in model.graph.node for name in node.output if name}
    used.update(item.name for item in model.graph.initializer)
    patched = 0
    for node_index in range(len(model.graph.node) - 1, -1, -1):
        node = model.graph.node[node_index]
        if node.op_type != "Einsum":
            continue
        equation = next(
            (attribute.s.decode() for attribute in node.attribute if attribute.name == "equation"),
            "",
        )
        if equation != "bs,d->bsd":
            continue
        input0, input1 = node.input
        output = node.output[0]
        prefix = output.replace("/", "_").lstrip("_")
        axes2 = unique_name(prefix + "_axes2", used)
        axes01 = unique_name(prefix + "_axes01", used)
        unsqueezed0 = unique_name(prefix + "_unsqueeze0", used)
        unsqueezed1 = unique_name(prefix + "_unsqueeze1", used)
        model.graph.initializer.extend([
            numpy_helper.from_array(np.asarray([2], dtype=np.int64), name=axes2),
            numpy_helper.from_array(np.asarray([0, 1], dtype=np.int64), name=axes01),
        ])
        replacement = [
            helper.make_node("Unsqueeze", [input0, axes2], [unsqueezed0], name=node.name + "_unsqueeze0"),
            helper.make_node("Unsqueeze", [input1, axes01], [unsqueezed1], name=node.name + "_unsqueeze1"),
            helper.make_node("Mul", [unsqueezed0, unsqueezed1], [output], name=node.name + "_mul"),
        ]
        model.graph.node.remove(node)
        for offset, replacement_node in enumerate(replacement):
            model.graph.node.insert(node_index + offset, replacement_node)
        patched += 1
    if patched != 1:
        raise RuntimeError(f"expected one rotary Einsum, patched {patched}")
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=False)
    save_external(model, path)
    report = work_dir / "reports" / "prefill_patch.json"
    report.write_text(
        json.dumps({
            "model": str(path),
            "replacement": "Einsum(bs,d->bsd) -> Unsqueeze + Unsqueeze + Mul",
            "patched_nodes": patched,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Patched {patched} prefill Einsum node: {path}")


if __name__ == "__main__":
    main()

