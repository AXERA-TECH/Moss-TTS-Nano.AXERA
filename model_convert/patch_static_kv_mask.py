#!/usr/bin/env python3
"""
Fix attention mask in static KV-cache ONNX models.

Problem: The static model pads the past KV cache with zeros and appends the current
token's key/value at position `past_seq` (e.g. 512 or 24).  The original causal mask
only allows positions 0..past_valid_lengths, which causes two bugs:
  1. The current token (at position `past_seq`) is masked out — it cannot self-attend.
  2. Position `past_valid_lengths` is a zero-padded slot that is incorrectly allowed.

Correct fix: the "invalid" (masked-out) set is:
    invalid = (pos >= N)  AND  (pos != past_seq)
            = Not(Less(pos, N))  AND  Not(Equal(pos, past_seq))

This is De Morgan's equivalent of  Not(Less(pos,N) OR Equal(pos,past_seq))  but avoids
the `Or` operator which is not supported by Pulsar2/AX650 compiler.

Implementation: we mutate the existing `Not` node into an `And` node whose inputs are
the two `Not` sub-expressions, so no downstream rewiring is needed.

Usage:
    python patch_static_kv_mask.py input.onnx output.onnx --current-pos 512
"""
from __future__ import annotations

import argparse

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _find_mask_nodes(m: onnx.ModelProto, past_seq: int):
    """
    Locate the KV-mask subgraph.

    Returns:
        pos_ids_name  – name of the constant position-ID initializer [1,1,1,total_seq]
        pos_valid_out – output name of the LessOrEqual(pos_ids, N) node  (pos <= N)
        and_out       – output name of the And(Less, LessOrEqual) node    (pos <= N)
        not_node      – the Not node whose input we will redirect
    """
    total_seq = past_seq + 1

    # Position IDs initializer: shape [1,1,1,total_seq], int64, values 0..total_seq-1
    pos_ids_name = None
    for init in m.graph.initializer:
        if (init.data_type == 7                            # int64
                and list(init.dims) == [1, 1, 1, total_seq]):
            try:
                arr = np.frombuffer(init.raw_data, dtype=np.int64)
                if arr[0] == 0 and arr[-1] == total_seq - 1:
                    pos_ids_name = init.name
                    break
            except Exception:
                continue

    if pos_ids_name is None:
        raise ValueError(f"Position-ID initializer [1,1,1,{total_seq}] not found")

    # LessOrEqual(pos_ids, N) — the dynamic operand (N) comes from past_valid_lengths
    le_node = next(
        (n for n in m.graph.node
         if n.op_type == 'LessOrEqual' and pos_ids_name in n.input),
        None,
    )
    if le_node is None:
        raise ValueError("LessOrEqual node using pos_ids not found")

    # past_valid_lengths reshape output = the OTHER input of LessOrEqual
    pvl_reshaped = next(i for i in le_node.input if i != pos_ids_name)
    le_out = le_node.output[0]

    # And(Less_out, LessOrEqual_out) -> and_out
    and_node = next(
        (n for n in m.graph.node if n.op_type == 'And' and le_out in n.input),
        None,
    )
    if and_node is None:
        raise ValueError("And node using LessOrEqual output not found")
    and_out = and_node.output[0]

    # Not(And_out) -> not_out
    not_node = next(
        (n for n in m.graph.node if n.op_type == 'Not' and and_out in n.input),
        None,
    )
    if not_node is None:
        raise ValueError("Not node using And output not found")

    return pos_ids_name, pvl_reshaped, and_out, not_node


def patch_model(input_path: str, output_path: str, current_pos: int) -> None:
    """
    Rewrite the KV-mask subgraph so the "invalid" mask becomes:
        invalid = Not(Less(pos, N))  AND  Not(Equal(pos, current_pos))
               = (pos >= N)  AND  (pos != current_pos)

    This avoids the `Or` operator (unsupported by Pulsar2) while producing exactly the
    same result as  Not(Less(pos,N) OR Equal(pos,current_pos)).

    Strategy:
      1. Add  Less(pos_ids, N)         → less_strict_out   (pos strictly < N)
      2. Add  Constant(current_pos)    → const_cur_name
      3. Add  Equal(pos_ids, current_pos) → is_current_out
      4. Add  Not(less_strict_out)     → not_less_out       (pos >= N)
      5. Add  Not(is_current_out)      → not_current_out    (pos != current_pos)
      6. Mutate the existing `Not` node → `And(not_less_out, not_current_out)`
         (reuse its output name so no downstream rewiring is needed)
    """
    m = onnx.load(input_path)

    pos_ids_name, pvl_reshaped, and_out, not_node = _find_mask_nodes(m, current_pos)

    p = f'/patch_{current_pos}'
    less_strict_out  = f'{p}_less_strict_output_0'    # pos < N
    const_cur_name   = f'{p}_current_pos'
    is_current_out   = f'{p}_is_current_output_0'     # pos == current_pos
    not_less_out     = f'{p}_not_less_output_0'       # pos >= N
    not_current_out  = f'{p}_not_current_output_0'    # pos != current_pos

    # New Less(pos_ids, N) — strictly less than past_valid_lengths
    less_strict = helper.make_node(
        'Less',
        inputs=[pos_ids_name, pvl_reshaped],
        outputs=[less_strict_out],
    )
    # Constant: current token position
    const_cur = helper.make_node(
        'Constant',
        inputs=[],
        outputs=[const_cur_name],
        value=numpy_helper.from_array(
            np.array([current_pos], dtype=np.int64).reshape(1, 1, 1, 1),
        ),
    )
    # Equal(pos_ids, current_pos)
    equal_cur = helper.make_node(
        'Equal',
        inputs=[pos_ids_name, const_cur_name],
        outputs=[is_current_out],
    )
    # Not(less_strict) = pos >= N
    not_less = helper.make_node(
        'Not',
        inputs=[less_strict_out],
        outputs=[not_less_out],
    )
    # Not(is_current) = pos != current_pos
    not_current = helper.make_node(
        'Not',
        inputs=[is_current_out],
        outputs=[not_current_out],
    )

    # Mutate the existing Not node → And(not_less, not_current)
    # Its output name stays the same, so all downstream consumers are automatically correct.
    not_node.op_type = 'And'
    del not_node.input[:]
    not_node.input.extend([not_less_out, not_current_out])

    # Insert new nodes right after the original And node (topological order)
    node_list = list(m.graph.node)
    and_idx = next(
        i for i, n in enumerate(node_list)
        if n.op_type == 'And' and any(o == and_out for o in n.output)
    )
    for offset, new_node in enumerate(
        [less_strict, const_cur, equal_cur, not_less, not_current], start=1
    ):
        node_list.insert(and_idx + offset, new_node)

    del m.graph.node[:]
    m.graph.node.extend(node_list)

    onnx.checker.check_model(m, full_check=False)
    onnx.save(m, output_path)
    print(f"Patched model saved → {output_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_onnx")
    ap.add_argument("output_onnx")
    ap.add_argument("--current-pos", type=int, required=True,
                    help="Position of current token in static KV (= past_seq, e.g. 512 or 24)")
    args = ap.parse_args()
    patch_model(args.input_onnx, args.output_onnx, args.current_pos)


if __name__ == "__main__":
    main()
