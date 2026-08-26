"""KV-mask rewrite compatible with current exporters that create position IDs via Range."""
from __future__ import annotations

import numpy as np
import onnx
from onnx import helper, numpy_helper


def patch_model(input_path: str, output_path: str, current_pos: int) -> None:
    """Allow the last fixed KV slot to attend to itself in every attention layer.

    The current exporter uses `Range -> Reshape` for position IDs instead of the
    initializer expected by the old patcher.  For each
    `Less(pos, ...) + LessOrEqual(pos, past_valid_length) -> And -> Not` mask,
    replace the final Not with `(pos >= N) AND (pos != current_pos)`.
    """
    model = onnx.load(input_path)
    nodes = list(model.graph.node)
    additions: list[tuple[int, list[onnx.NodeProto]]] = []
    patched = 0

    for idx, le_node in enumerate(nodes):
        if le_node.op_type != "LessOrEqual" or len(le_node.input) != 2:
            continue
        le_out = le_node.output[0]
        and_index = next(
            (i for i, node in enumerate(nodes) if node.op_type == "And" and le_out in node.input),
            None,
        )
        if and_index is None:
            continue
        and_node = nodes[and_index]
        and_out = and_node.output[0]
        not_node = next((node for node in nodes if node.op_type == "Not" and and_out in node.input), None)
        if not_node is None:
            continue

        # In this graph the other LessOrEqual input is the reshaped
        # past_valid_lengths scalar.  The position tensor is paired with the
        # preceding Less node in the same mask block.
        less_node = next(
            (node for node in nodes if node.op_type == "Less" and node.output and node.output[0] in and_node.input),
            None,
        )
        if less_node is None or len(less_node.input) != 2:
            continue
        position_name = next((name for name in le_node.input if name in less_node.input), None)
        if position_name is None:
            continue
        valid_length_name = next(name for name in le_node.input if name != position_name)
        prefix = f"/patch_static_kv_{current_pos}_{idx}"
        less_out = f"{prefix}_less_output_0"
        const_name = f"{prefix}_current_pos"
        equal_out = f"{prefix}_equal_output_0"
        not_less_out = f"{prefix}_not_less_output_0"
        not_equal_out = f"{prefix}_not_equal_output_0"
        replacement = [
            helper.make_node("Less", [position_name, valid_length_name], [less_out]),
            helper.make_node(
                "Constant", [], [const_name],
                value=numpy_helper.from_array(np.array([current_pos], dtype=np.int64).reshape(1, 1, 1, 1)),
            ),
            helper.make_node("Equal", [position_name, const_name], [equal_out]),
            helper.make_node("Not", [less_out], [not_less_out]),
            helper.make_node("Not", [equal_out], [not_equal_out]),
        ]
        not_node.op_type = "And"
        del not_node.input[:]
        not_node.input.extend([not_less_out, not_equal_out])
        additions.append((and_index + 1, replacement))
        patched += 1

    if not patched:
        raise ValueError("No Range-based KV mask blocks were found")
    for index, replacement in reversed(additions):
        nodes[index:index] = replacement
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, output_path)
    print(f"Patched {patched} Range-based KV masks → {output_path}")
