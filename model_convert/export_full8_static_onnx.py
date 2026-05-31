#!/usr/bin/env python3
"""
Convert model to static.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import onnx
import onnx.shape_inference
import sys
from pathlib import Path

# patch_static_kv_mask is in the same directory as this script
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from patch_static_kv_mask import patch_model as _patch_kv_mask

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SOURCE_DIR   = REPO_ROOT / "models" / "MOSS-TTS-Nano-100M-ONNX"
DEFAULT_STATIC_DIR   = REPO_ROOT / "models" / "onnxsim-static-tts"
DEFAULT_OUTPUT_DIR   = REPO_ROOT / "models" / "onnxsim-static-tts-full8"

STATIC_COPY_MODELS = [
    "moss_tts_prefill.onnx",
    "moss_tts_local_decoder.onnx",
    "moss_tts_local_fixed_sampled_frame.onnx",
]

STATIC_COPY_DATA_FILES = [
    "moss_tts_global_shared.data",
    "moss_tts_local_shared.data",
    "moss_tts_prefill.data",
    "moss_tts_local_decoder.data",
    "moss_tts_local_fixed_sampled_frame.data",
]

STATIC_COPY_META = [
    "tokenizer.model",
    "tts_browser_onnx_meta.json",
    "browser_poc_manifest.json",
]

DYNAMIC_MODELS: dict[str, dict] = {
    "moss_tts_decode_step.onnx": {
        "batch": 1,
        "step_seq": 1,
        "past_seq": None,       # filled from --global-past-len
        "total_seq": None,      # past_seq + 1
    },
    "moss_tts_local_cached_step.onnx": {
        "batch": 1,
        "local_past_seq": None,  # filled from --local-past-len
        "local_total_seq": None, # local_past_seq + 1
    },
}


def _set_dim(dim: onnx.TensorShapeProto.Dimension, value: int) -> bool:
    if dim.HasField("dim_value") and dim.dim_value == int(value) and not dim.dim_param:
        return False
    dim.ClearField("dim_param")
    dim.dim_value = int(value)
    return True


def staticize_model(
    model: onnx.ModelProto,
    dim_map: dict[str, int],
) -> tuple[onnx.ModelProto, int]:
    """将模型中所有出现在 dim_map 中的符号维度替换为静态整数值。"""
    changed = 0
    value_infos = (
        list(model.graph.input)
        + list(model.graph.output)
        + list(model.graph.value_info)
    )
    for value_info in value_infos:
        tensor_type = value_info.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        for dim in tensor_type.shape.dim:
            if dim.dim_param and dim.dim_param in dim_map:
                changed += _set_dim(dim, dim_map[dim.dim_param])
    return model, changed


def run_onnxsim(model: onnx.ModelProto, model_name: str) -> onnx.ModelProto:
    try:
        from onnxsim import simplify  # type: ignore[import]
        print(f"  Running onnxsim on {model_name} ...")
        simplified, ok = simplify(model)
        if ok:
            print(f"  onnxsim OK for {model_name}")
            return simplified
        else:
            print(f"  [Warning] onnxsim returned ok=False for {model_name}, keeping original")
            return model
    except Exception as exc:
        print(f"  [Warning] onnxsim failed for {model_name}: {exc}")
        return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="固化 TTS decode_step / local_cached_step 的动态 KV 维度，生成全 8 静态 ONNX 目录"
    )
    parser.add_argument("--source-dir",     default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--static-tts-dir", default=str(DEFAULT_STATIC_DIR))
    parser.add_argument("--output-dir",     default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--global-past-len", type=int, default=512,
                        help="decode_step past KV cache 静态长度 (默认 512)")
    parser.add_argument("--local-past-len",  type=int, default=24,
                        help="local_cached_step 本地 KV cache 静态长度 (默认 24)")
    parser.add_argument("--no-onnxsim",  action="store_true",
                        help="跳过 onnxsim 优化")
    parser.add_argument("--force", action="store_true",
                        help="若输出目录已存在则覆盖")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir   = Path(args.source_dir).expanduser().resolve()
    static_dir   = Path(args.static_tts_dir).expanduser().resolve()
    output_dir   = Path(args.output_dir).expanduser().resolve()

    print(f"源目录 (动态原始 ONNX): {source_dir}")
    print(f"静态 TTS 目录 (onnxsim):  {static_dir}")
    print(f"输出目录:                 {output_dir}")
    print(f"global_past_len={args.global_past_len}, local_past_len={args.local_past_len}")

    if not source_dir.exists():
        sys.exit(f"[ERROR] source_dir 不存在: {source_dir}")
    if not static_dir.exists():
        sys.exit(f"[ERROR] static_tts_dir 不存在: {static_dir}")

    if output_dir.exists() and not args.force:
        sys.exit(
            f"[ERROR] 输出目录已存在: {output_dir}\n"
            "使用 --force 参数覆盖，或手动删除该目录后重试。"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    # 填充动态模型的维度映射
    DYNAMIC_MODELS["moss_tts_decode_step.onnx"]["past_seq"]   = args.global_past_len
    DYNAMIC_MODELS["moss_tts_decode_step.onnx"]["total_seq"]  = args.global_past_len + 1
    DYNAMIC_MODELS["moss_tts_local_cached_step.onnx"]["local_past_seq"]  = args.local_past_len
    DYNAMIC_MODELS["moss_tts_local_cached_step.onnx"]["local_total_seq"] = args.local_past_len + 1

    # Step 1: 复制 onnxsim 优化后的 3 个静态模型及其依赖文件
    print("\n[Step 1] 复制已有静态模型 (onnxsim-static-tts) ...")
    copied = []
    for fname in STATIC_COPY_MODELS + STATIC_COPY_DATA_FILES + STATIC_COPY_META:
        src = static_dir / fname
        dst = output_dir / fname
        if src.exists():
            shutil.copy2(src, dst)
            copied.append(fname)
        else:
            print(f"  [Skip] 文件不存在: {src}")
    print(f"  复制 {len(copied)} 个文件完成")

    # Step 2: 处理 2 个动态模型
    print("\n[Step 2] 静态化动态 KV-cache 模型 ...")
    for model_filename, dim_map in DYNAMIC_MODELS.items():
        src_path = source_dir / model_filename
        if not src_path.exists():
            print(f"  [ERROR] 源模型不存在: {src_path}")
            continue

        print(f"\n  处理: {model_filename}")
        print(f"  维度映射: {dim_map}")

        # 2a. 加载（含 external data）
        print(f"  加载模型（含权重）...")
        model = onnx.load_model(str(src_path), load_external_data=True)

        # 2b. 应用静态维度
        model, n_changed = staticize_model(model, dim_map)
        print(f"  固化了 {n_changed} 个维度")

        # 2c. Shape inference
        print(f"  运行 shape inference ...")
        try:
            model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=False)
        except Exception as exc:
            print(f"  [Warning] shape_inference 失败（非致命）: {exc}")

        # 2d. onnxsim
        if not args.no_onnxsim:
            model = run_onnxsim(model, model_filename)

        # 2e. 保存至临时文件，再应用 KV-mask 注意力补丁
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            tmp_path = tmp.name
        onnx.save_model(
            model, tmp_path,
            save_as_external_data=False,  # 临时文件内联存储，便于 patch 读取
        )

        # 2f. 应用 KV-mask 补丁 (pos < N OR pos == current_pos)
        current_pos = dim_map.get("past_seq") or dim_map.get("local_past_seq")
        print(f"  应用 KV-mask 补丁 (current_pos={current_pos}) ...")
        patched_tmp = tmp_path + "_patched.onnx"
        _patch_kv_mask(tmp_path, patched_tmp, current_pos)
        os.unlink(tmp_path)

        # Reload and re-run onnxsim after patch to clean up dead nodes
        patched_model = onnx.load(patched_tmp)
        os.unlink(patched_tmp)
        if not args.no_onnxsim:
            patched_model = run_onnxsim(patched_model, f"{model_filename} (post-patch)")

        # 2g. 保存最终模型（使用独立 external data 文件）
        stem = Path(model_filename).stem
        data_filename = f"{stem}.data"
        dst_path = output_dir / model_filename
        print(f"  保存至 {dst_path} (external data: {data_filename})")
        onnx.save_model(
            patched_model,
            str(dst_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_filename,
            convert_attribute=False,
        )
        print(f"  OK: {dst_path}")

    # 汇总
    print("\n完成！输出目录内容:")
    for f in sorted(output_dir.iterdir()):
        size_mb = f.stat().st_size / 1024 / 1024
        print(f"  {f.name:60s}  {size_mb:8.1f} MB")


if __name__ == "__main__":
    main()
