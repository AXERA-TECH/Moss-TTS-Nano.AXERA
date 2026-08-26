#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import helper


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replace full present-KV outputs with the single newly generated KV row."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    data_path = output.with_suffix(".data")
    if output.exists() or data_path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output} / {data_path}")

    model = onnx.load(source)
    producers = {name: node for node in model.graph.node for name in node.output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    identities: list[onnx.NodeProto] = []
    for output_info in list(model.graph.output)[1:]:
        output_name = output_info.name
        producer = producers.get(output_name)
        if producer is None or producer.op_type != "Concat":
            raise SystemExit(f"expected Concat producer for {output_name}")
        if len(producer.input) != 2 or not producer.input[0].startswith("past_"):
            raise SystemExit(
                f"unexpected present-KV inputs for {output_name}: {list(producer.input)}"
            )
        new_kv_name = producer.input[1]
        internal_name = f"{output_name}_full_internal"
        for output_index, name in enumerate(producer.output):
            if name == output_name:
                producer.output[output_index] = internal_name
        for consumer in consumers.get(output_name, []):
            for input_index, name in enumerate(consumer.input):
                if name == output_name:
                    consumer.input[input_index] = internal_name
        identities.append(
            helper.make_node(
                "Identity",
                inputs=[new_kv_name],
                outputs=[output_name],
                name=f"NewKvOnly_{output_name}",
            )
        )
        shape = output_info.type.tensor_type.shape.dim
        if len(shape) != 4:
            raise SystemExit(f"unexpected output rank for {output_name}: {len(shape)}")
        shape[1].dim_value = 1

    model.graph.node.extend(identities)

    onnx.checker.check_model(model)
    onnx.save_model(
        model,
        output,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_path.name,
        size_threshold=1024,
        convert_attribute=False,
    )
    onnx.checker.check_model(str(output))
    reloaded = onnx.load(output, load_external_data=False)
    print(
        f"wrote {output} nodes={len(reloaded.graph.node)} "
        f"outputs={len(reloaded.graph.output)} data={data_path}"
    )


if __name__ == "__main__":
    main()
