from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def patch_file(src: Path, dst: Path) -> None:
    model = onnx.load(str(src))

    clip_outputs = {f"/Clip_{index}_output_0" for index in range(2, 34, 2)}
    new_nodes = []
    removed = 0
    for node in model.graph.node:
        if node.op_type == "Clip" and any(output in clip_outputs for output in node.output):
            removed += 1
            continue
        new_nodes.append(node)

    for output_name in sorted(clip_outputs):
        new_nodes.append(
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=[output_name],
                name=f"Constant_patch08_{output_name.replace('/', '_')}",
                value=helper.make_tensor("", TensorProto.INT64, [1], [0]),
            )
        )

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    if not any(init.name == "audio_random_u" for init in model.graph.initializer):
        model.graph.initializer.append(
            numpy_helper.from_array(np.zeros((1, 16), dtype=np.float32), name="audio_random_u")
        )

    kept_inputs = [graph_input for graph_input in model.graph.input if graph_input.name != "audio_random_u"]
    del model.graph.input[:]
    model.graph.input.extend(kept_inputs)

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    print(f"patched audio argmax: removed {removed} Clip nodes, wrote {dst}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch local_fixed_sampled_frame audio sampling to argmax.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    patch_file(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
