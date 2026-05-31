"""
patch_01_codec_mod_xor.py
=========================
修复 codec_decode / codec_decode_step 中 Pulsar2 不支持的算子：
  - Mod(x, 2)  →  Cast(f32) → Div(2.0) → Floor → Cast(i64) → Mul(2) → Sub
  - Xor(a, b)  →  Equal(a, b) → Not

输入：ptq_build/onnx/ 中的 codec decode ONNX（已是 onnxsim 静态副本）
输出：原地覆盖写回，同时保存 patched_*.onnx 备份

用法：
    python patches/patch_01_codec_mod_xor.py                  # 使用默认路径
    python patches/patch_01_codec_mod_xor.py \\
        --input  /path/to/decode_full.onnx /path/to/decode_step.onnx \\
        --output /path/out_full.onnx       /path/out_step.onnx
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_PATCHES_DIR = Path(__file__).resolve().parent
_ONNX_DIR    = _PATCHES_DIR.parent / "onnx"

DEFAULT_INPUTS = [
    _ONNX_DIR / "moss_audio_tokenizer_decode_full.onnx",
    _ONNX_DIR / "moss_audio_tokenizer_decode_step.onnx",
]


def _unique(base: str, used: set[str]) -> str:
    name = base
    i = 0
    while name in used:
        name = f"{base}_{i}"
        i += 1
    used.add(name)
    return name


def _sort_topologically(model: onnx.ModelProto) -> onnx.ModelProto:
    """Topologically sort graph nodes so ONNX checker doesn't complain (Kahn's algorithm)."""
    available: set[str] = set()
    for inp in model.graph.input:
        available.add(inp.name)
    for init in model.graph.initializer:
        available.add(init.name)
    remaining = list(range(len(model.graph.node)))
    sorted_nodes: list[int] = []
    while remaining:
        added = [idx for idx in remaining
                 if all((not x or x in available) for x in model.graph.node[idx].input)]
        if not added:
            sorted_nodes.extend(remaining)
            break
        for idx in added:
            for out in model.graph.node[idx].output:
                if out:
                    available.add(out)
            sorted_nodes.append(idx)
        remaining = [i for i in remaining if i not in set(added)]
    new_nodes = [model.graph.node[i] for i in sorted_nodes]
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model


def patch_mod_xor(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int, int]:
    """替换所有 Mod / Xor 节点，返回 (patched_model, mod_count, xor_count)。"""
    used: set[str] = set()
    for n in model.graph.node:
        used.update(n.output)
    for init in model.graph.initializer:
        used.add(init.name)

    to_remove: list[onnx.NodeProto] = []
    new_nodes:  list[onnx.NodeProto] = []
    new_inits:  list[onnx.TensorProto] = []
    mod_count = xor_count = 0

    for node in model.graph.node:

        # ── Mod(x, 2)  →  x - floor(x/2)*2 ─────────────────────────────
        if node.op_type == "Mod":
            x   = node.input[0]
            out = node.output[0]
            p   = out.replace("/", "_").lstrip("_")

            c_f32    = _unique(p + "_cast_f32",  used)
            two_f    = _unique(p + "_two_f",     used)
            div_out  = _unique(p + "_div",       used)
            flr_out  = _unique(p + "_floor",     used)
            c_i64    = _unique(p + "_cast_i64",  used)
            two_i    = _unique(p + "_two_i",     used)
            mul_out  = _unique(p + "_mul",       used)

            new_inits += [
                numpy_helper.from_array(np.array(2.0, dtype=np.float32), name=two_f),
                numpy_helper.from_array(np.array(2,   dtype=np.int64),   name=two_i),
            ]
            new_nodes += [
                helper.make_node("Cast",  [x],            [c_f32],  to=TensorProto.FLOAT),
                helper.make_node("Div",   [c_f32, two_f], [div_out]),
                helper.make_node("Floor", [div_out],      [flr_out]),
                helper.make_node("Cast",  [flr_out],      [c_i64],  to=TensorProto.INT64),
                helper.make_node("Mul",   [c_i64, two_i], [mul_out]),
                helper.make_node("Sub",   [x, mul_out],   [out]),
            ]
            to_remove.append(node)
            mod_count += 1

        # ── Xor(a, b)  →  Not(Equal(a, b)) ──────────────────────────────
        elif node.op_type == "Xor":
            a, b = node.input[0], node.input[1]
            out  = node.output[0]
            p    = out.replace("/", "_").lstrip("_")
            eq   = _unique(p + "_eq", used)

            new_nodes += [
                helper.make_node("Equal", [a, b],  [eq]),
                helper.make_node("Not",   [eq],    [out]),
            ]
            to_remove.append(node)
            xor_count += 1

    for n in to_remove:
        model.graph.node.remove(n)
    model.graph.node.extend(new_nodes)
    model.graph.initializer.extend(new_inits)

    model = _sort_topologically(model)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model, mod_count, xor_count


def patch_file(src: Path, dst: Path) -> None:
    print(f"  [patch_01] {src.name} → {dst.name}")
    model = onnx.load(str(src))
    model, mod_cnt, xor_cnt = patch_mod_xor(model)
    if mod_cnt == 0 and xor_cnt == 0:
        print("             nothing to patch, skipping.")
        return
    print(f"             replaced {mod_cnt} Mod + {xor_cnt} Xor node(s)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    backup = dst.parent / ("patched_" + dst.name)
    shutil.copy2(str(dst), str(backup))
    print(f"             written  → {dst.name}  (backup → {backup.name})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch Mod/Xor ops for Pulsar2 compatibility.")
    parser.add_argument("--input",  nargs="*", help="Input ONNX file(s).")
    parser.add_argument("--output", nargs="*", help="Output ONNX file(s). Must match --input count.")
    args = parser.parse_args()

    if args.input:
        inputs  = [Path(p) for p in args.input]
        outputs = [Path(p) for p in args.output] if args.output else inputs
    else:
        inputs = outputs = DEFAULT_INPUTS

    assert len(inputs) == len(outputs), "--input and --output must have the same count"
    for src, dst in zip(inputs, outputs):
        patch_file(src, dst)


if __name__ == "__main__":
    main()
