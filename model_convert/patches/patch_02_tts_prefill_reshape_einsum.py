"""
patch_02_tts_prefill_reshape_einsum.py
======================================
修复 tts_prefill 中 Pulsar2 前端不兼容的两个问题：

  问题1 – 动态 Reshape shape
    模型中 24 个 Reshape 节点的 shape 输入由 Shape→Slice→Concat 动态计算，
    PTQ 校准期间无法静态推导输出 shape。
    修复：用 onnx.shape_inference 推断静态 shape，替换为 Constant 初始化器。

  问题2 – Einsum("bs,d->bsd") 不支持
    Pulsar2 不支持 Einsum 算子。
    修复：替换为等价的 Unsqueeze + Mul：
      inp0(B,S) → Unsqueeze([2]) → (B,S,1)
      inp1(D)   → Unsqueeze([0,1]) → (1,1,D)
      Mul with broadcast → (B,S,D)

输入：ptq_build/onnx/moss_tts_prefill.onnx（onnxsim 静态副本）
输出：原地覆盖写回，同时保存 patched_moss_tts_prefill.onnx 备份

用法：
    python patches/patch_02_tts_prefill_reshape_einsum.py
    python patches/patch_02_tts_prefill_reshape_einsum.py \\
        --input /path/to/moss_tts_prefill.onnx --output /path/out.onnx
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

DEFAULT_INPUT  = _ONNX_DIR / "moss_tts_prefill.onnx"
DEFAULT_OUTPUT = _ONNX_DIR / "moss_tts_prefill.onnx"


def _unique(base: str, used: set[str]) -> str:
    name = base
    i = 0
    while name in used:
        name = f"{base}_{i}"
        i += 1
    used.add(name)
    return name


# ── 补丁1：固化动态 Reshape shape ────────────────────────────────────────────

def fix_dynamic_reshape(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """
    将 shape 输入为动态计算（非 initializer）的 Reshape 节点，
    替换 shape 输入为从 value_info 读取的静态 Constant。
    """
    model = onnx.shape_inference.infer_shapes(model)

    init_names = {i.name for i in model.graph.initializer}
    vi_map     = {vi.name: vi for vi in model.graph.value_info}
    # graph output 也可能有 shape 信息
    for o in model.graph.output:
        vi_map[o.name] = o

    count = 0
    for node in model.graph.node:
        if node.op_type != "Reshape" or len(node.input) < 2:
            continue
        shape_input = node.input[1]
        if shape_input in init_names:
            continue  # 已经是静态常量

        out_name = node.output[0]
        vi = vi_map.get(out_name)
        if vi is None:
            print(f"  [WARN] Cannot find shape info for Reshape output {out_name}, skipping.")
            continue

        dims = vi.type.tensor_type.shape.dim
        static_shape = [d.dim_value for d in dims]
        if 0 in static_shape:
            print(f"  [WARN] Reshape output {out_name} has 0-dim, skipping.")
            continue

        const_name = shape_input + "_static_const"
        # 避免重名
        existing = {i.name for i in model.graph.initializer}
        suffix = 0
        while const_name in existing:
            const_name = shape_input + f"_static_const_{suffix}"
            suffix += 1

        model.graph.initializer.append(
            numpy_helper.from_array(
                np.array(static_shape, dtype=np.int64), name=const_name
            )
        )
        node.input[1] = const_name
        count += 1

    return model, count


# ── 补丁2：Einsum("bs,d->bsd") → Unsqueeze + Mul ─────────────────────────────

def fix_einsum(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """将 Einsum("bs,d->bsd") 替换为 Unsqueeze + Mul。"""
    used: set[str] = set()
    for n in model.graph.node:
        used.update(n.output)
    for init in model.graph.initializer:
        used.add(init.name)

    to_remove: list[onnx.NodeProto] = []
    new_nodes:  list[onnx.NodeProto] = []
    new_inits:  list[onnx.TensorProto] = []
    count = 0

    for node in model.graph.node:
        if node.op_type != "Einsum":
            continue

        equation = ""
        for attr in node.attribute:
            if attr.name == "equation":
                equation = attr.s.decode()
        if equation != "bs,d->bsd":
            print(f"  [WARN] Unsupported Einsum equation '{equation}', skipping.")
            continue

        inp0, inp1 = node.input[0], node.input[1]
        out_name   = node.output[0]
        p          = out_name.replace("/", "_").lstrip("_")

        axes2_name  = _unique(p + "_axes2",  used)
        axes01_name = _unique(p + "_axes01", used)
        unsq0_out   = _unique(p + "_unsq0",  used)
        unsq1_out   = _unique(p + "_unsq1",  used)

        new_inits += [
            numpy_helper.from_array(np.array([2],    dtype=np.int64), name=axes2_name),
            numpy_helper.from_array(np.array([0, 1], dtype=np.int64), name=axes01_name),
        ]
        new_nodes += [
            helper.make_node("Unsqueeze", [inp0, axes2_name],      [unsq0_out]),
            helper.make_node("Unsqueeze", [inp1, axes01_name],     [unsq1_out]),
            helper.make_node("Mul",       [unsq0_out, unsq1_out],  [out_name]),
        ]
        to_remove.append(node)
        count += 1

    for n in to_remove:
        model.graph.node.remove(n)
    model.graph.node.extend(new_nodes)
    model.graph.initializer.extend(new_inits)

    return model, count


# ── 入口 ─────────────────────────────────────────────────────────────────────

def patch_file(src: Path, dst: Path) -> None:
    print(f"  [patch_02] {src.name}")
    model = onnx.load(str(src))

    model, reshape_cnt = fix_dynamic_reshape(model)
    print(f"             fixed {reshape_cnt} dynamic Reshape shape(s)")

    model, einsum_cnt = fix_einsum(model)
    print(f"             fixed {einsum_cnt} Einsum node(s)")

    if reshape_cnt == 0 and einsum_cnt == 0:
        print("             nothing to patch, skipping save.")
        return

    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    backup = dst.parent / ("patched_" + dst.name)
    shutil.copy2(str(dst), str(backup))
    print(f"             written  → {dst.name}  (backup → {backup.name})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch dynamic Reshape + Einsum for tts_prefill.")
    parser.add_argument("--input",  default=str(DEFAULT_INPUT),  help="Input ONNX.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output ONNX.")
    args = parser.parse_args()
    patch_file(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
