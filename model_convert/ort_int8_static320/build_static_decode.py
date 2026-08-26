#!/usr/bin/env python3
"""Build fixed-KV decode ONNX variants from the validated dynamic model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


WORK_DIR = Path(__file__).resolve().parent
CONVERT_ROOT = WORK_DIR.parents[1]
DEFAULT_SOURCE = (
    CONVERT_ROOT
    / "model_convert"
    / "quant_short_dynamic"
    / "onnxsim"
    / "tts_short_256"
    / "moss_tts_decode_step.onnx"
)
DEFAULT_PACKAGE_SOURCE = DEFAULT_SOURCE.parent
DEFAULT_OUTPUT = WORK_DIR / "onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def shape(value_info: onnx.ValueInfoProto) -> list[int | str]:
    return [
        int(dim.dim_value) if dim.HasField("dim_value") else str(dim.dim_param)
        for dim in value_info.type.tensor_type.shape.dim
    ]


def set_dim(dim: onnx.TensorShapeProto.Dimension, value: int) -> None:
    dim.ClearField("dim_param")
    dim.dim_value = int(value)


def force_shape(value_info: onnx.ValueInfoProto, dims: list[int]) -> None:
    tensor_shape = value_info.type.tensor_type.shape
    if len(tensor_shape.dim) != len(dims):
        raise ValueError(
            f"rank mismatch for {value_info.name}: {len(tensor_shape.dim)} != {len(dims)}"
        )
    for dim, value in zip(tensor_shape.dim, dims, strict=True):
        set_dim(dim, value)


def staticize(model: onnx.ModelProto, kv_len: int) -> None:
    dim_map = {
        "batch": 1,
        "step_seq": 1,
        "past_seq": kv_len,
        "total_seq": kv_len + 1,
    }
    for value_info in (
        list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)
    ):
        tensor_type = value_info.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        for dim in tensor_type.shape.dim:
            if dim.dim_param in dim_map:
                set_dim(dim, dim_map[dim.dim_param])

    force_shape(model.graph.input[0], [1, 1, 17])
    force_shape(model.graph.input[1], [1])
    for value_info in model.graph.input[2:]:
        force_shape(value_info, [1, kv_len, 12, 64])
    force_shape(model.graph.output[0], [1, 1, 768])
    for value_info in model.graph.output[1:]:
        force_shape(value_info, [1, kv_len + 1, 12, 64])


def patch_range_kv_masks(model: onnx.ModelProto, current_pos: int) -> int:
    """Mask padded fixed-KV slots while keeping the appended current row visible."""
    nodes = list(model.graph.node)
    additions: list[tuple[int, list[onnx.NodeProto]]] = []
    patched = 0

    for index, le_node in enumerate(nodes):
        if le_node.op_type != "LessOrEqual" or len(le_node.input) != 2:
            continue
        le_output = le_node.output[0]
        and_index = next(
            (
                node_index
                for node_index, node in enumerate(nodes)
                if node.op_type == "And" and le_output in node.input
            ),
            None,
        )
        if and_index is None:
            continue
        and_node = nodes[and_index]
        not_node = next(
            (
                node
                for node in nodes
                if node.op_type == "Not" and and_node.output[0] in node.input
            ),
            None,
        )
        if not_node is None:
            continue
        less_node = next(
            (
                node
                for node in nodes
                if node.op_type == "Less"
                and node.output
                and node.output[0] in and_node.input
            ),
            None,
        )
        if less_node is None or len(less_node.input) != 2:
            continue
        position_name = next(
            (name for name in le_node.input if name in less_node.input), None
        )
        if position_name is None:
            continue
        valid_length_name = next(
            name for name in le_node.input if name != position_name
        )
        prefix = f"/static320_mask_{index}"
        less_output = f"{prefix}/less"
        current_pos_name = f"{prefix}/current_pos"
        equal_output = f"{prefix}/equal"
        not_less_output = f"{prefix}/not_less"
        not_equal_output = f"{prefix}/not_equal"
        replacement = [
            helper.make_node(
                "Less", [position_name, valid_length_name], [less_output], name=f"{prefix}/Less"
            ),
            helper.make_node(
                "Constant",
                [],
                [current_pos_name],
                name=f"{prefix}/Constant",
                value=numpy_helper.from_array(
                    np.asarray([current_pos], dtype=np.int64).reshape(1, 1, 1, 1)
                ),
            ),
            helper.make_node(
                "Equal", [position_name, current_pos_name], [equal_output], name=f"{prefix}/Equal"
            ),
            helper.make_node(
                "Not", [less_output], [not_less_output], name=f"{prefix}/NotLess"
            ),
            helper.make_node(
                "Not", [equal_output], [not_equal_output], name=f"{prefix}/NotEqual"
            ),
        ]
        not_node.op_type = "And"
        not_node.name = f"{prefix}/PaddedSlotMask"
        del not_node.input[:]
        not_node.input.extend([not_less_output, not_equal_output])
        additions.append((and_index + 1, replacement))
        patched += 1

    if patched == 0:
        # The validated dynamic onnxsim graph uses the newer direct form:
        # Less(position, past_valid + 1) AND
        # LessOrEqual(position, past_valid), followed directly by Where.
        # After staticization the appended current row is fixed at kv_len, not
        # at past_valid. Rewrite the allowed-position condition to:
        # position < past_valid OR position == kv_len.
        direct_additions: list[tuple[int, list[onnx.NodeProto]]] = []
        direct_masks = 0
        for le_index, le_node in enumerate(nodes):
            if le_node.op_type != "LessOrEqual" or not le_node.output:
                continue
            and_index = next(
                (
                    node_index
                    for node_index, node in enumerate(nodes)
                    if node.op_type == "And" and le_node.output[0] in node.input
                ),
                None,
            )
            if and_index is None:
                continue
            and_node = nodes[and_index]
            has_less = any(
                node.op_type == "Less"
                and node.output
                and node.output[0] in and_node.input
                for node in nodes
            )
            has_where = any(
                node.op_type == "Where"
                and node.input
                and node.input[0] == and_node.output[0]
                for node in nodes
            )
            if not has_less or not has_where:
                continue
            less_node = next(
                node
                for node in nodes
                if node.op_type == "Less"
                and node.output
                and node.output[0] in and_node.input
            )
            position_name = next(
                (name for name in le_node.input if name in less_node.input), None
            )
            if position_name is None:
                continue
            valid_length_name = next(
                name for name in le_node.input if name != position_name
            )
            prefix = f"/static320_direct_mask_{le_index}"
            valid_less_output = f"{prefix}/valid_less"
            current_pos_name = f"{prefix}/current_pos"
            current_equal_output = f"{prefix}/current_equal"
            replacement = [
                helper.make_node(
                    "Less",
                    [position_name, valid_length_name],
                    [valid_less_output],
                    name=f"{prefix}/ValidLess",
                ),
                helper.make_node(
                    "Constant",
                    [],
                    [current_pos_name],
                    name=f"{prefix}/CurrentPos",
                    value=numpy_helper.from_array(
                        np.asarray([current_pos], dtype=np.int64).reshape(1, 1, 1, 1)
                    ),
                ),
                helper.make_node(
                    "Equal",
                    [position_name, current_pos_name],
                    [current_equal_output],
                    name=f"{prefix}/CurrentEqual",
                ),
            ]
            and_node.op_type = "Or"
            and_node.name = f"{prefix}/AllowedPositions"
            del and_node.input[:]
            and_node.input.extend([valid_less_output, current_equal_output])
            direct_additions.append((and_index, replacement))
            direct_masks += 1
        if direct_masks != 12:
            raise ValueError(
                "unsupported KV mask graph: expected 12 direct masks or legacy masks, "
                f"found {direct_masks} direct masks"
            )
        for index, replacement in reversed(direct_additions):
            nodes[index:index] = replacement
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        print(f"Rewrote {direct_masks} direct KV masks for fixed current row {current_pos}")
        return direct_masks
    for index, replacement in reversed(additions):
        nodes[index:index] = replacement
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return patched


def make_new_row_outputs(model: onnx.ModelProto, kv_len: int) -> int:
    """Expose only the appended KV row while retaining full KV internally."""
    new_nodes: list[onnx.NodeProto] = []
    changed = 0
    graph_outputs = list(model.graph.output)
    for output in graph_outputs[1:]:
        public_name = output.name
        internal_name = f"{public_name}_full_cache"
        producer_found = False
        for node in model.graph.node:
            for output_index, name in enumerate(node.output):
                if name == public_name:
                    node.output[output_index] = internal_name
                    producer_found = True
            for input_index, name in enumerate(node.input):
                if name == public_name:
                    node.input[input_index] = internal_name
        if not producer_found:
            raise ValueError(f"producer not found for graph output {public_name}")
        index_name = f"{public_name}_new_row_index"
        new_nodes.append(
            helper.make_node(
                "Constant",
                [],
                [index_name],
                name=f"{public_name}/NewRowIndex",
                value=numpy_helper.from_array(np.asarray([kv_len], dtype=np.int64)),
            )
        )
        new_nodes.append(
            helper.make_node(
                "Gather",
                [internal_name, index_name],
                [public_name],
                axis=1,
                name=f"{public_name}/NewRowGather",
            )
        )
        force_shape(output, [1, 1, 12, 64])
        changed += 1
    model.graph.node.extend(new_nodes)
    return changed


def simplify_model(model: onnx.ModelProto) -> onnx.ModelProto:
    from onnxsim import simplify

    simplified, ok = simplify(model, check_n=0, perform_optimization=True)
    if not ok:
        raise RuntimeError("onnxsim validation returned false")
    return simplified


def save_external(model: onnx.ModelProto, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data_path = path.with_suffix(".data")
    path.unlink(missing_ok=True)
    data_path.unlink(missing_ok=True)
    onnx.save_model(
        model,
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_path.name,
        size_threshold=1024,
        convert_attribute=False,
    )


def copy_package_files(source_dir: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for source in sorted(source_dir.iterdir()):
        if source.name.startswith("moss_tts_decode_step"):
            continue
        target = destination / source.name
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(os.path.relpath(source, destination), target)


def update_metadata(package_dir: Path, kv_len: int, kv_output: str) -> None:
    meta_path = package_dir / "tts_browser_onnx_meta.json"
    manifest_path = package_dir / "browser_poc_manifest.json"
    for path in (meta_path, manifest_path):
        if path.is_symlink():
            payload = json.loads(path.resolve().read_text(encoding="utf-8"))
            path.unlink()
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
        if path.name == "tts_browser_onnx_meta.json":
            static_shapes = dict(payload.get("static_shapes", {}))
            static_shapes["decode_past_seq"] = kv_len
            static_shapes["decode_total_seq"] = kv_len + 1
            static_shapes["decode_kv_output"] = kv_output
            static_shapes.pop("kept_dynamic_models", None)
            payload["static_shapes"] = static_shapes
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build static full-cache and new-row decode ONNX models."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--package-source", type=Path, default=DEFAULT_PACKAGE_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--kv-len", type=int, default=320)
    parser.add_argument("--skip-onnxsim", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    package_source = args.package_source.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if args.kv_len <= 0:
        raise ValueError("--kv-len must be positive")
    if not source.is_file():
        raise FileNotFoundError(source)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise FileExistsError(f"refusing to overwrite non-empty directory: {output_dir}")

    tmp_dir = WORK_DIR / ".work_tmp"
    for directory in (
        tmp_dir / "tmp",
        tmp_dir / "matplotlib",
        tmp_dir / "xdg_cache",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_dir / "tmp")
    os.environ["MPLCONFIGDIR"] = str(tmp_dir / "matplotlib")
    os.environ["XDG_CACHE_HOME"] = str(tmp_dir / "xdg_cache")

    if args.force and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    codec_source = package_source.parent / "codec_static_128"
    codec_link = output_dir / "codec_static_128"
    if codec_source.exists() and not codec_link.exists():
        os.symlink(os.path.relpath(codec_source, output_dir), codec_link)

    print(f"Loading dynamic decode: {source}")
    model = onnx.load_model(str(source), load_external_data=True)
    staticize(model, args.kv_len)
    mask_count = patch_range_kv_masks(model, args.kv_len)
    if not args.skip_onnxsim:
        print("Running onnxsim for static full-cache model...")
        model = simplify_model(model)
    onnx.checker.check_model(model, full_check=False)

    new_row_model = onnx.ModelProto()
    new_row_model.CopyFrom(model)
    output_count = make_new_row_outputs(new_row_model, args.kv_len)
    if not args.skip_onnxsim:
        print("Running onnxsim for static new-row model...")
        new_row_model = simplify_model(new_row_model)
    onnx.checker.check_model(new_row_model, full_check=False)

    # save_external mutates TensorProto storage metadata in-place. Keep both
    # in-memory variants complete until all graph transformations are done.
    full_package = output_dir / "fp32_full"
    copy_package_files(package_source, full_package)
    full_path = full_package / "moss_tts_decode_step.onnx"
    save_external(model, full_path)
    update_metadata(full_package, args.kv_len, "full-cache")

    new_row_package = output_dir / "fp32_newkv"
    copy_package_files(package_source, new_row_package)
    new_row_path = new_row_package / "moss_tts_decode_step.onnx"
    save_external(new_row_model, new_row_path)
    update_metadata(new_row_package, args.kv_len, "new-row")

    manifest = {
        "kind": "moss_tts_static_decode_build",
        "source": str(source),
        "source_sha256": sha256(source),
        "source_data_sha256": sha256(source.with_suffix(".data")),
        "kv_len": args.kv_len,
        "mask_blocks_patched": mask_count,
        "new_row_outputs": output_count,
        "onnxsim": not args.skip_onnxsim,
        "models": {},
    }
    for variant, path in (("fp32_full", full_path), ("fp32_newkv", new_row_path)):
        loaded = onnx.load_model(str(path), load_external_data=False)
        manifest["models"][variant] = {
            "onnx": str(path),
            "onnx_sha256": sha256(path),
            "data_sha256": sha256(path.with_suffix(".data")),
            "onnx_bytes": path.stat().st_size,
            "data_bytes": path.with_suffix(".data").stat().st_size,
            "inputs": {item.name: shape(item) for item in loaded.graph.input},
            "outputs": {item.name: shape(item) for item in loaded.graph.output},
            "operators": dict(sorted(Counter(node.op_type for node in loaded.graph.node).items())),
        }
    manifest_path = output_dir / "build_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
