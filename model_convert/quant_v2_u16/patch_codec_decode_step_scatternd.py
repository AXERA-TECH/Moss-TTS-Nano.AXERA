#!/usr/bin/env python3
"""Remove scalar-offset ScatterND updates from static codec decode-step ONNX.

The exported streaming decoder represents every scalar state update as
``ScatterND(offset, [0], updated_offset)``.  Each ScatterND only feeds the
corresponding state output; it does not feed the audio decoder.  AX650's CV
backend currently rejects this scalar ScatterND lowering at runtime.  Rewire
the output cast to the already computed ``updated_offset`` value instead.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import onnx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def prune_unreachable_nodes(model: onnx.ModelProto) -> None:
    """Keep only nodes needed by graph outputs, preserving original order."""
    producer = {output: node for node in model.graph.node for output in node.output if output}
    required = {output.name for output in model.graph.output}
    keep_ids: set[int] = set()
    pending = list(required)
    while pending:
        tensor = pending.pop()
        node = producer.get(tensor)
        if node is None or id(node) in keep_ids:
            continue
        keep_ids.add(id(node))
        pending.extend(name for name in node.input if name)
    kept = [node for node in model.graph.node if id(node) in keep_ids]
    del model.graph.node[:]
    model.graph.node.extend(kept)


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Keep external tensor references as references.  Source and output live in
    # the same directory, so the existing .data file remains valid.
    model = onnx.load(source, load_external_data=False)
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    removed: list[str] = []
    retained: list[onnx.NodeProto] = []
    for node in model.graph.node:
        if node.op_type != "ScatterND":
            retained.append(node)
            continue
        if len(node.input) != 3 or len(node.output) != 1:
            raise RuntimeError(f"Unexpected ScatterND interface: {node.name}")
        output_name = node.output[0]
        update_name = node.input[2]
        direct_consumers = consumers.get(output_name, [])
        if not direct_consumers:
            raise RuntimeError(f"ScatterND has no consumer: {node.name}")
        # In this static graph the scalar ScatterND result goes only through a
        # final Cast to one of *_offset_out_N graph outputs.
        for consumer in direct_consumers:
            if consumer.op_type != "Cast":
                raise RuntimeError(
                    f"Refuse to rewrite non-output ScatterND {node.name}: consumer {consumer.name} is {consumer.op_type}"
                )
            for index, value in enumerate(consumer.input):
                if value == output_name:
                    consumer.input[index] = update_name
        removed.append(node.name)

    if len(removed) != 16:
        raise RuntimeError(f"Expected 16 offset ScatterND nodes, rewrote {len(removed)}: {removed}")
    del model.graph.node[:]
    model.graph.node.extend(retained)
    prune_unreachable_nodes(model)
    onnx.save_model(model, output)
    # External initializers are resolved relative to the model filename, not
    # the current shell directory.  Validate after saving for that reason.
    onnx.checker.check_model(str(output))
    print(f"Wrote {output}")
    print(f"Removed {len(removed)} scalar offset ScatterND nodes")
    for name in removed:
        print(f"  {name}")


if __name__ == "__main__":
    main()
