#!/usr/bin/env python3
"""
Prepare onnxsim-exported models + patches for PTQ build.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# ── 路径定义 ──────────────────────────────────────────────────────────────────
THIS_DIR    = Path(__file__).resolve().parent
PKG_ROOT    = THIS_DIR.parent

TTS_FULL8_DIR  = PKG_ROOT / "models" / "onnxsim-static-tts-full8"
CODEC_SIM_DIR  = PKG_ROOT / "models" / "onnxsim-static-codec"
PATCHES_DIR    = THIS_DIR / "patches"
ONNX_OUT_DIR   = THIS_DIR / "onnx"

# ── 来源 → 目标文件名映射 ──────────────────────────────────────────────────────
SOURCES: list[tuple[Path, str]] = [
    # TTS (5 个)
    (TTS_FULL8_DIR / "moss_tts_prefill.onnx",                   "moss_tts_prefill.onnx"),
    (TTS_FULL8_DIR / "moss_tts_local_decoder.onnx",             "moss_tts_local_decoder.onnx"),
    (TTS_FULL8_DIR / "moss_tts_local_fixed_sampled_frame.onnx", "moss_tts_local_fixed_sampled_frame.onnx"),
    (TTS_FULL8_DIR / "moss_tts_decode_step.onnx",               "moss_tts_decode_step.onnx"),
    (TTS_FULL8_DIR / "moss_tts_local_cached_step.onnx",         "moss_tts_local_cached_step.onnx"),
    # Codec (3 个)
    (CODEC_SIM_DIR / "moss_audio_tokenizer_encode.onnx",        "moss_audio_tokenizer_encode.onnx"),
    (CODEC_SIM_DIR / "moss_audio_tokenizer_decode_full.onnx",   "moss_audio_tokenizer_decode_full.onnx"),
    (CODEC_SIM_DIR / "moss_audio_tokenizer_decode_step.onnx",   "moss_audio_tokenizer_decode_step.onnx"),
]

# 需要从 onnxsim-static-tts-full8 复制大型 .data 外部权重文件
DATA_SOURCES: list[tuple[Path, str]] = [
    (TTS_FULL8_DIR / "moss_tts_prefill.data",                   "moss_tts_prefill.data"),
    (TTS_FULL8_DIR / "moss_tts_local_decoder.data",             "moss_tts_local_decoder.data"),
    (TTS_FULL8_DIR / "moss_tts_local_fixed_sampled_frame.data", "moss_tts_local_fixed_sampled_frame.data"),
    (TTS_FULL8_DIR / "moss_tts_decode_step.data",               "moss_tts_decode_step.data"),
    (TTS_FULL8_DIR / "moss_tts_local_cached_step.data",         "moss_tts_local_cached_step.data"),
    (CODEC_SIM_DIR / "moss_audio_tokenizer_encode.data",        "moss_audio_tokenizer_encode.data"),
    (CODEC_SIM_DIR / "moss_audio_tokenizer_decode_full.data",   "moss_audio_tokenizer_decode_full.data"),
    (CODEC_SIM_DIR / "moss_audio_tokenizer_decode_step.data",   "moss_audio_tokenizer_decode_step.data"),
]


def copy_file(src: Path, dst: Path, force: bool) -> None:
    if not src.exists():
        print(f"  [SKIP] {src} not found")
        return
    if dst.exists() and not force:
        print(f"  [EXISTS] {dst.name}")
        return
    shutil.copy2(str(src), str(dst))
    print(f"  [COPY] {src.name} → {dst}")


def _sort_topologically(model: "onnx.ModelProto") -> "onnx.ModelProto":
    """Topologically sort graph nodes so ONNX checker doesn't complain."""
    import onnx
    # Build output→node map
    output_to_node: dict[str, int] = {}
    for i, node in enumerate(model.graph.node):
        for out in node.output:
            if out:
                output_to_node[out] = i
    # Known inputs (graph inputs + initializers)
    available: set[str] = set()
    for inp in model.graph.input:
        available.add(inp.name)
    for init in model.graph.initializer:
        available.add(init.name)
    # Topological sort via Kahn's algorithm
    remaining = list(range(len(model.graph.node)))
    sorted_nodes = []
    while remaining:
        added = []
        for idx in remaining:
            node = model.graph.node[idx]
            if all((not inp or inp in available) for inp in node.input):
                added.append(idx)
        if not added:
            # Cycle or missing input – just append what's left in original order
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


def patch_prefill_einsum_inline(model_path: Path) -> None:
    """
    Apply Einsum('bs,d->bsd') → Unsqueeze+Mul fix to tts_prefill in-place,
    without calling onnx.checker (which fails on onnxsim-reordered graphs).
    Runs onnxsim afterward to fold constants and fix topology.
    """
    import onnx, onnxsim
    from onnx import helper, numpy_helper
    import numpy as np

    print(f"  [patch_prefill] {model_path.name}")
    model = onnx.load(str(model_path))

    used: set[str] = set()
    for n in model.graph.node:
        used.update(n.output)
    for init in model.graph.initializer:
        used.add(init.name)

    def _unique(base: str) -> str:
        name, i = base, 0
        while name in used:
            name = f"{base}_{i}"; i += 1
        used.add(name)
        return name

    to_remove, new_nodes, new_inits = [], [], []
    count = 0
    for node in model.graph.node:
        if node.op_type != "Einsum":
            continue
        eq = next((a.s.decode() for a in node.attribute if a.name == "equation"), "")
        if eq != "bs,d->bsd":
            continue
        inp0, inp1 = node.input[0], node.input[1]
        out_name = node.output[0]
        p = out_name.replace("/", "_").lstrip("_")
        axes2  = _unique(p + "_axes2")
        axes01 = _unique(p + "_axes01")
        u0     = _unique(p + "_unsq0")
        u1     = _unique(p + "_unsq1")
        new_inits += [
            numpy_helper.from_array(np.array([2],    dtype=np.int64), name=axes2),
            numpy_helper.from_array(np.array([0, 1], dtype=np.int64), name=axes01),
        ]
        new_nodes += [
            helper.make_node("Unsqueeze", [inp0, axes2],  [u0]),
            helper.make_node("Unsqueeze", [inp1, axes01], [u1]),
            helper.make_node("Mul",       [u0,   u1],     [out_name]),
        ]
        to_remove.append(node)
        count += 1

    for i, orig in enumerate(to_remove):
        idx = list(model.graph.node).index(orig)
        model.graph.node.remove(orig)
        for j, rn in enumerate(new_nodes[i*3:(i+1)*3]):
            model.graph.node.insert(idx + j, rn)
    model.graph.initializer.extend(new_inits)
    print(f"             fixed {count} Einsum node(s)")

    # Topological sort to satisfy ONNX checker
    model = _sort_topologically(model)
    model = onnx.shape_inference.infer_shapes(model)

    # Post-patch onnxsim to fold Unsqueeze(Constant) → initializer
    model_sim, ok = onnxsim.simplify(model)
    if ok:
        model = model_sim
        print("             post-patch onnxsim OK")
    else:
        print("             [WARN] onnxsim returned not-ok, proceeding")

    onnx.save(model, str(model_path))
    print(f"             saved → {model_path.name}")


def topo_sort_model_file(path: Path) -> None:
    """Load model, apply topological sort, save back in-place.
    Required before calling patch scripts that use onnx.checker on onnxsim-processed graphs."""
    import onnx
    model = onnx.load(str(path))
    model = _sort_topologically(model)
    onnx.save(model, str(path))
    print(f"  [topo-sort] {path.name} re-sorted OK")


def patch_codec_encode_constants(model_path: Path) -> None:
    """Fold constant-only ops in codec encode for Pulsar2 PTQ."""
    import os
    import onnx
    import numpy as np
    from onnx import numpy_helper

    print(f"  [patch_codec_encode] fold constant-only ops: {model_path.name}")
    model = onnx.load(str(model_path))
    model = onnx.shape_inference.infer_shapes(model)

    constant_tensors = {}
    for node in model.graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        value_attr = next((attr for attr in node.attribute if attr.name == "value"), None)
        if value_attr is not None and value_attr.HasField("t"):
            constant_tensors[node.output[0]] = numpy_helper.to_array(value_attr.t)

    initializers = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    static_shapes = {}
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        tensor_type = value.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        dims = []
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(dim.dim_value)
            else:
                # All exported models in this package are batch=1 static models.
                dims.append(1)
        static_shapes[value.name] = np.array(dims, dtype=np.int64)
    remove_nodes = []
    new_initializers = []
    existing_initializers = {init.name for init in model.graph.initializer}

    def add_initializer(name: str, array: np.ndarray) -> None:
        if name in existing_initializers:
            return
        new_initializers.append(numpy_helper.from_array(array, name=name))
        existing_initializers.add(name)
        initializers[name] = array

    def get_const(name: str) -> np.ndarray | None:
        if name in initializers:
            return initializers[name]
        if name in constant_tensors:
            return constant_tensors[name]
        return None

    for node in model.graph.node:
        if node.op_type != "Constant" or len(node.output) != 1:
            continue
        value = get_const(node.output[0])
        if value is None:
            continue
        add_initializer(node.output[0], value)
        remove_nodes.append(node)

    for node in model.graph.node:
        if node.op_type != "Reciprocal" or len(node.input) != 1 or len(node.output) != 1:
            continue
        if node.input[0] not in constant_tensors:
            continue
        value = constant_tensors[node.input[0]].astype(np.float32)
        add_initializer(node.output[0], np.reciprocal(value))
        remove_nodes.append(node)

    for node in model.graph.node:
        if node.op_type != "ConstantOfShape" or len(node.input) != 1 or len(node.output) != 1:
            continue
        shape = None
        if node.input[0] in constant_tensors:
            shape = constant_tensors[node.input[0]]
        elif node.input[0] in initializers:
            shape = initializers[node.input[0]]
        if shape is None:
            continue
        fill = np.array([0], dtype=np.float32)
        value_attr = next((attr for attr in node.attribute if attr.name == "value"), None)
        if value_attr is not None and value_attr.HasField("t"):
            fill = numpy_helper.to_array(value_attr.t)
        add_initializer(node.output[0], np.full(tuple(shape.astype(np.int64).tolist()), fill.reshape(-1)[0], dtype=fill.dtype))
        remove_nodes.append(node)

    for node in model.graph.node:
        if node.op_type != "Shape" or len(node.input) != 1 or len(node.output) != 1:
            continue
        shape = static_shapes.get(node.input[0])
        if shape is None:
            continue
        start = 0
        end = len(shape)
        for attr in node.attribute:
            if attr.name == "start":
                start = attr.i
            elif attr.name == "end":
                end = attr.i
        add_initializer(node.output[0], shape[start:end])
        remove_nodes.append(node)

    for node in model.graph.node:
        if node.op_type != "Slice" or len(node.input) < 3 or len(node.output) != 1:
            continue
        data = get_const(node.input[0])
        starts = get_const(node.input[1])
        ends = get_const(node.input[2])
        if data is None or starts is None or ends is None:
            continue
        axes = get_const(node.input[3]) if len(node.input) >= 4 and node.input[3] else None
        steps = get_const(node.input[4]) if len(node.input) >= 5 and node.input[4] else None
        axes = axes.astype(np.int64).tolist() if axes is not None else list(range(len(starts)))
        steps = steps.astype(np.int64).tolist() if steps is not None else [1] * len(starts)
        slices = [slice(None)] * data.ndim
        for s, e, a, st in zip(starts.astype(np.int64).tolist(), ends.astype(np.int64).tolist(), axes, steps):
            if a < 0:
                a += data.ndim
            slices[a] = slice(s, e, st)
        add_initializer(node.output[0], data[tuple(slices)])
        remove_nodes.append(node)

    for node in model.graph.node:
        if node.op_type not in {"Mul", "Equal", "Where"} or len(node.output) != 1:
            continue
        vals = [get_const(inp) for inp in node.input]
        if any(v is None for v in vals):
            continue
        if node.op_type == "Mul":
            add_initializer(node.output[0], np.multiply(vals[0], vals[1]))
        elif node.op_type == "Equal":
            add_initializer(node.output[0], np.equal(vals[0], vals[1]))
        elif node.op_type == "Where":
            add_initializer(node.output[0], np.where(vals[0], vals[1], vals[2]))
        remove_nodes.append(node)

    for node in model.graph.node:
        if node.op_type != "Identity" or len(node.input) != 1 or len(node.output) != 1:
            continue
        value = get_const(node.input[0])
        if value is None:
            continue
        add_initializer(node.output[0], value)
        remove_nodes.append(node)

    for node in model.graph.node:
        if node.op_type != "Concat" or len(node.output) != 1:
            continue
        vals = [get_const(inp) for inp in node.input]
        if any(v is None for v in vals):
            continue
        axis = 0
        for attr in node.attribute:
            if attr.name == "axis":
                axis = attr.i
        add_initializer(node.output[0], np.concatenate(vals, axis=axis))
        remove_nodes.append(node)

    for node in model.graph.node:
        if node.op_type != "Expand" or len(node.input) != 2 or len(node.output) != 1:
            continue
        data = get_const(node.input[0])
        shape = get_const(node.input[1])
        if data is None or shape is None:
            continue
        add_initializer(node.output[0], np.broadcast_to(data, tuple(shape.astype(np.int64).tolist())).copy())
        remove_nodes.append(node)

    for node in remove_nodes:
        model.graph.node.remove(node)
    model.graph.initializer.extend(new_initializers)
    model = _sort_topologically(model)

    data_name = model_path.with_suffix(".data").name
    tmp_path = model_path.with_suffix(".tmp.onnx")
    for p in (tmp_path,):
        if p.exists():
            p.unlink()
    onnx.save_model(
        model,
        str(tmp_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
    )
    os.replace(tmp_path, model_path)
    print(f"             folded {len(remove_nodes)} node(s)")


def run_patch(script_name: str, input_path: Path, output_path: Path) -> None:
    """Run a patch script via its main() function with --input / --output args."""
    script = PATCHES_DIR / script_name
    if not script.exists():
        print(f"  [ERROR] Patch script not found: {script}")
        sys.exit(1)
    import importlib.util
    spec = importlib.util.spec_from_file_location("_patch", str(script))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Temporarily patch sys.argv so argparse in patch scripts gets our args
    orig_argv = sys.argv
    sys.argv = [str(script), "--input", str(input_path), "--output", str(output_path)]
    try:
        mod.main()
    finally:
        sys.argv = orig_argv


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare onnxsim models + patches for full8 PTQ build.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing ONNX files.")
    parser.add_argument("--tts-full8-dir", default=str(TTS_FULL8_DIR),
                        help="Directory containing static TTS ONNX files exported by export_full8_static_onnx.py.")
    parser.add_argument("--codec-sim-dir", default=str(CODEC_SIM_DIR),
                        help="Directory containing static codec ONNX files.")
    args = parser.parse_args()

    tts_full8_dir = Path(args.tts_full8_dir).expanduser().resolve()
    codec_sim_dir = Path(args.codec_sim_dir).expanduser().resolve()
    sources = [
        (tts_full8_dir / "moss_tts_prefill.onnx",                   "moss_tts_prefill.onnx"),
        (tts_full8_dir / "moss_tts_local_decoder.onnx",             "moss_tts_local_decoder.onnx"),
        (tts_full8_dir / "moss_tts_local_fixed_sampled_frame.onnx", "moss_tts_local_fixed_sampled_frame.onnx"),
        (tts_full8_dir / "moss_tts_decode_step.onnx",               "moss_tts_decode_step.onnx"),
        (tts_full8_dir / "moss_tts_local_cached_step.onnx",         "moss_tts_local_cached_step.onnx"),
        (codec_sim_dir / "moss_audio_tokenizer_encode.onnx",        "moss_audio_tokenizer_encode.onnx"),
        (codec_sim_dir / "moss_audio_tokenizer_decode_full.onnx",   "moss_audio_tokenizer_decode_full.onnx"),
        (codec_sim_dir / "moss_audio_tokenizer_decode_step.onnx",   "moss_audio_tokenizer_decode_step.onnx"),
    ]
    data_sources = [
        (tts_full8_dir / "moss_tts_prefill.data",                   "moss_tts_prefill.data"),
        (tts_full8_dir / "moss_tts_local_decoder.data",             "moss_tts_local_decoder.data"),
        (tts_full8_dir / "moss_tts_local_fixed_sampled_frame.data", "moss_tts_local_fixed_sampled_frame.data"),
        (tts_full8_dir / "moss_tts_decode_step.data",               "moss_tts_decode_step.data"),
        (tts_full8_dir / "moss_tts_local_cached_step.data",         "moss_tts_local_cached_step.data"),
        (codec_sim_dir / "moss_audio_tokenizer_encode.data",        "moss_audio_tokenizer_encode.data"),
        (codec_sim_dir / "moss_audio_tokenizer_decode_full.data",   "moss_audio_tokenizer_decode_full.data"),
        (codec_sim_dir / "moss_audio_tokenizer_decode_step.data",   "moss_audio_tokenizer_decode_step.data"),
    ]

    ONNX_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== Step 1: Copy onnxsim ONNX source models ===")
    for src, dst_name in sources:
        copy_file(src, ONNX_OUT_DIR / dst_name, args.force)

    print("\n=== Step 2: Copy .data external weight files (if present) ===")
    for src, dst_name in data_sources:
        if src.exists():
            copy_file(src, ONNX_OUT_DIR / dst_name, args.force)
    for data_dir in (tts_full8_dir, codec_sim_dir):
        for src in sorted(data_dir.glob("*.data")):
            copy_file(src, ONNX_OUT_DIR / src.name, args.force)

    print("\n=== Step 3: Apply patch_01 → codec_decode / codec_decode_step (Mod + Xor) ===")
    for codec_name in ["moss_audio_tokenizer_decode_full.onnx", "moss_audio_tokenizer_decode_step.onnx"]:
        codec_path = ONNX_OUT_DIR / codec_name
        if codec_path.exists():
            topo_sort_model_file(codec_path)
            run_patch("patch_01_codec_mod_xor.py", codec_path, codec_path)
        else:
            print(f"  [SKIP] {codec_name} not found")

    print("\n=== Step 4: Apply patch_02 → tts_prefill (Reshape + Einsum) ===")
    prefill = ONNX_OUT_DIR / "moss_tts_prefill.onnx"
    if prefill.exists():
        patch_prefill_einsum_inline(prefill)
    else:
        print("  [SKIP] moss_tts_prefill.onnx not found")

    print("\n=== Step 5: Apply patch_08 → tts_local_fixed_sampled_frame (audio argmax) ===")
    fixed_frame = ONNX_OUT_DIR / "moss_tts_local_fixed_sampled_frame.onnx"
    if fixed_frame.exists():
        topo_sort_model_file(fixed_frame)
        run_patch("patch_08_tts_fixed_frame_audio_argmax.py", fixed_frame, fixed_frame)
    else:
        print("  [SKIP] moss_tts_local_fixed_sampled_frame.onnx not found")

    print("\n=== Step 6: Apply codec constant-shape patches ===")
    codec_encode = ONNX_OUT_DIR / "moss_audio_tokenizer_encode.onnx"
    if codec_encode.exists():
        patch_codec_encode_constants(codec_encode)
    else:
        print("  [SKIP] moss_audio_tokenizer_encode.onnx not found")
    codec_decode_step = ONNX_OUT_DIR / "moss_audio_tokenizer_decode_step.onnx"
    if codec_decode_step.exists():
        patch_codec_encode_constants(codec_decode_step)
    else:
        print("  [SKIP] moss_audio_tokenizer_decode_step.onnx not found")

    print("\n=== Step 7: Apply patch_05 → tts_decode_step (Einsum → Unsqueeze+Mul) ===")
    decode_step = ONNX_OUT_DIR / "moss_tts_decode_step.onnx"
    if decode_step.exists():
        topo_sort_model_file(decode_step)
        run_patch("patch_05_decode_step_einsum.py", decode_step, decode_step)
    else:
        print("  [SKIP] moss_tts_decode_step.onnx not found")

    print("\n=== Step 8: Apply patch_05 → tts_local_cached_step (Einsum → Unsqueeze+Mul) ===")
    local_cached = ONNX_OUT_DIR / "moss_tts_local_cached_step.onnx"
    if local_cached.exists():
        topo_sort_model_file(local_cached)
        run_patch("patch_05_decode_step_einsum.py", local_cached, local_cached)
    else:
        print("  [SKIP] moss_tts_local_cached_step.onnx not found")

    print("\n=== Done ===")
    print(f"All models written to: {ONNX_OUT_DIR}")
    print("Next: run  bash build_full8_ptq.sh  (in base env with pulsar2 activated)")


if __name__ == "__main__":
    main()
