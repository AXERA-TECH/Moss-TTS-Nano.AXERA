"""
patch_03_tts_fixed_frame_axclip.py
===================================
修复 tts_local_fixed_sampled_frame 中的 AxClip dtype mismatch 问题：

  错误：AxClip, dtype.num_bits=16, lut.output_dtype.num_bits=32
  原因：ReduceSum(int64) → Clip(int64, max=24) 路径中，AX650 将 int64
        映射为 S32，生成 32-bit LUT，与全局 U16 量化不兼容。

修复（ONNX 预处理）：
  1. ReduceSum 输出后插入 Cast(int64 → float32)
  2. Clip 的 max initializer 从 int64(24) 改为 float32(24.0)
  3. GatherElements 的 indices 输入前插入 Cast(float32 → int64)

⚠️  修复后必须在 config_tts_local_fixed_sampled_frame.json 中禁用 onnxsim：
    "onnx_opt": { "enable_onnxsim": false }
    否则 onnxslim 会把 Cast(i64→f32)→...→Cast(f32→i64) 链折叠删除，补丁失效。

输入：ptq_build/onnx/moss_tts_local_fixed_sampled_frame.onnx
输出：原地覆盖写回，同时保存 patched_moss_tts_local_fixed_sampled_frame.onnx 备份

用法：
    python patches/patch_03_tts_fixed_frame_axclip.py
    python patches/patch_03_tts_fixed_frame_axclip.py \\
        --input /path/in.onnx --output /path/out.onnx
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
_MODEL_NAME  = "moss_tts_local_fixed_sampled_frame.onnx"

DEFAULT_INPUT  = _ONNX_DIR / _MODEL_NAME
DEFAULT_OUTPUT = _ONNX_DIR / _MODEL_NAME


def _sort_topologically(model: onnx.ModelProto) -> onnx.ModelProto:
    """Kahn's algorithm topo-sort so ONNX checker doesn't complain."""
    available: set[str] = {inp.name for inp in model.graph.input}
    available.update(init.name for init in model.graph.initializer)
    remaining = list(range(len(model.graph.node)))
    sorted_idx: list[int] = []
    while remaining:
        added = [i for i in remaining
                 if all((not x or x in available) for x in model.graph.node[i].input)]
        if not added:
            sorted_idx.extend(remaining)
            break
        for i in added:
            available.update(o for o in model.graph.node[i].output if o)
        sorted_idx.extend(added)
        added_set = set(added)
        remaining = [i for i in remaining if i not in added_set]
    new_nodes = [model.graph.node[i] for i in sorted_idx]
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model


def _unique(base: str, used: set[str]) -> str:
    name = base
    i = 0
    while name in used:
        name = f"{base}_{i}"
        i += 1
    used.add(name)
    return name


def _collect_used_names(model: onnx.ModelProto) -> set[str]:
    used: set[str] = set()
    for n in model.graph.node:
        used.update(n.input)
        used.update(n.output)
    for init in model.graph.initializer:
        used.add(init.name)
    return used


def fix_axclip_dtype(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int, int, int]:
    """
    执行三步修复，返回 (model, reducesum_cnt, clip_cnt, gather_cnt)。
    """
    used = _collect_used_names(model)
    new_nodes:  list[onnx.NodeProto] = []
    reducesum_cnt = clip_cnt = gather_cnt = 0

    # ── 步骤 1：ReduceSum 输出后插入 Cast(int64 → float32) ─────────────────
    # 先记录哪些 ReduceSum 输出需要被替换（避免边遍历边修改）
    rs_remap: dict[str, str] = {}  # old_output → new_f32_output

    for node in model.graph.node:
        if node.op_type != "ReduceSum":
            continue
        # 检查输出类型：只处理 int64 的 ReduceSum
        # （shape_inference 之后可从 value_info 确认，但为了通用性直接全部处理）
        orig_out = node.output[0]
        cast_out = _unique(orig_out + "_f32", used)
        rs_remap[orig_out] = cast_out
        new_nodes.append(
            helper.make_node("Cast", [orig_out], [cast_out], to=TensorProto.FLOAT)
        )
        reducesum_cnt += 1

    # 将所有非 ReduceSum 节点中对 rs_remap 旧输出的引用替换为新输出
    if rs_remap:
        for node in model.graph.node:
            if node.op_type == "ReduceSum":
                continue
            for i, inp in enumerate(node.input):
                if inp in rs_remap:
                    node.input[i] = rs_remap[inp]
        for out in model.graph.output:
            if out.name in rs_remap:
                out.name = rs_remap[out.name]

    # ── 步骤 2：Clip 的 max initializer int64(24) → float32(24.0) ──────────
    # 找出所有 Clip 节点的 max 输入（第3个 input，index=2）
    clip_max_names: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "Clip" and len(node.input) >= 3:
            clip_max_names.add(node.input[2])

    to_replace_inits: list[tuple[onnx.TensorProto, onnx.TensorProto]] = []
    for init in model.graph.initializer:
        if init.name not in clip_max_names:
            continue
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.int64:
            new_init = numpy_helper.from_array(
                arr.astype(np.float32), name=init.name
            )
            to_replace_inits.append((init, new_init))
            clip_cnt += 1

    for old, new in to_replace_inits:
        model.graph.initializer.remove(old)
        model.graph.initializer.append(new)

    # ── 步骤 3：GatherElements indices 前插入 Cast(float32 → int64) ─────────
    gather_remap: dict[str, str] = {}  # old_indices → new_i64_indices

    for node in model.graph.node:
        if node.op_type != "GatherElements" or len(node.input) < 2:
            continue
        idx_inp = node.input[1]
        # 如果该输入已经在 rs_remap 的新输出（float32），则需要转回 int64
        if idx_inp not in gather_remap:
            cast_out = _unique(idx_inp + "_i64", used)
            gather_remap[idx_inp] = cast_out
            new_nodes.append(
                helper.make_node("Cast", [idx_inp], [cast_out], to=TensorProto.INT64)
            )
            gather_cnt += 1
        node.input[1] = gather_remap[idx_inp]

    model.graph.node.extend(new_nodes)
    model = onnx.shape_inference.infer_shapes(model)
    # Topo-sort before checking (onnxsim-processed graphs may have checker-non-compliant order)
    model = _sort_topologically(model)
    onnx.checker.check_model(model)
    return model, reducesum_cnt, clip_cnt, gather_cnt


def patch_file(src: Path, dst: Path) -> None:
    print(f"  [patch_03] {src.name}")
    model = onnx.load(str(src))
    model, rs_cnt, clip_cnt, gather_cnt = fix_axclip_dtype(model)
    print(f"             ReduceSum cast(i64→f32): {rs_cnt}  "
          f"Clip max→f32: {clip_cnt}  GatherElements cast(f32→i64): {gather_cnt}")

    if rs_cnt == 0 and clip_cnt == 0 and gather_cnt == 0:
        print("             nothing to patch, skipping save.")
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    backup = dst.parent / ("patched_" + dst.name)
    shutil.copy2(str(dst), str(backup))
    print(f"             written  → {dst.name}  (backup → {backup.name})")
    print("  [patch_03] ⚠️  Remember: set \"enable_onnxsim\": false in config JSON!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch AxClip dtype mismatch for tts_local_fixed_sampled_frame."
    )
    parser.add_argument("--input",  default=str(DEFAULT_INPUT),  help="Input ONNX.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output ONNX.")
    args = parser.parse_args()
    patch_file(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
