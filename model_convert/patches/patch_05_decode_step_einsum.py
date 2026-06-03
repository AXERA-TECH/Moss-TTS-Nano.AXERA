
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

_PATCHES_DIR = Path(__file__).resolve().parent
_ONNX_DIR    = _PATCHES_DIR.parent / "onnx"

TARGETS = [
    _ONNX_DIR / "moss_tts_decode_step_static.onnx",
    _ONNX_DIR / "moss_tts_local_cached_step_static.onnx",
]


def _unique(base: str, used: set[str]) -> str:
    name, i = base, 0
    while name in used:
        name = f"{base}_{i}"; i += 1
    used.add(name)
    return name


def fix_einsum(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Replace Einsum('bs,d->bsd') with Unsqueeze + Mul (same as patch_02)."""
    used: set[str] = set()
    for n in model.graph.node:
        used.update(n.output)
    for init in model.graph.initializer:
        used.add(init.name)

    to_remove, new_nodes, new_inits = [], [], []
    count = 0

    for node in model.graph.node:
        if node.op_type != "Einsum":
            continue
        equation = next((a.s.decode() for a in node.attribute if a.name == "equation"), "")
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
            helper.make_node("Unsqueeze", [inp0, axes2_name],     [unsq0_out]),
            helper.make_node("Unsqueeze", [inp1, axes01_name],    [unsq1_out]),
            helper.make_node("Mul",       [unsq0_out, unsq1_out], [out_name]),
        ]
        to_remove.append(node)
        count += 1

    # Insert replacement nodes at the original Einsum position to preserve topological order
    for i, orig_node in enumerate(to_remove):
        replacement = new_nodes[i*3:(i+1)*3]
        idx = list(model.graph.node).index(orig_node)
        model.graph.node.remove(orig_node)
        for j, rn in enumerate(replacement):
            model.graph.node.insert(idx + j, rn)
    model.graph.initializer.extend(new_inits)
    return model, count


def patch_file(src: Path, dst: Path) -> None:
    print(f"  [patch_05] {src.name}")
    model = onnx.load(str(src))
    model, cnt = fix_einsum(model)
    print(f"             fixed {cnt} Einsum node(s)")
    if cnt == 0:
        print("             nothing to patch, skipping save.")
        return
    model = onnx.shape_inference.infer_shapes(model)
    try:
        onnx.checker.check_model(model)
    except Exception as exc:
        print(f"             [WARN] onnx checker skipped after patch: {exc}")

    # Run onnxsim to fold constant Unsqueeze nodes.
    # This breaks the Unsqueeze+Unsqueeze+Mul pattern that Pulsar2's internal
    # onnxslim would otherwise reconstruct back into Einsum.
    try:
        import onnxsim
        model_sim, ok = onnxsim.simplify(model)
        if ok:
            model = model_sim
            print("             post-patch onnxsim OK")
        else:
            print("             [WARN] onnxsim failed, proceeding without simplification")
    except ImportError:
        print("             [WARN] onnxsim not installed, skipping post-patch simplification")

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(
        model,
        str(dst),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=dst.with_suffix(".data").name,
        size_threshold=1024,
    )
    backup = dst.parent / ("patched_" + dst.name)
    shutil.copy2(str(dst), str(backup))
    print(f"             written  → {dst.name}  (backup → {backup.name})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch Einsum for decode_step / local_cached_step.")
    parser.add_argument("--input",  default=None, help="Single input ONNX (optional).")
    parser.add_argument("--output", default=None, help="Single output ONNX (optional).")
    args = parser.parse_args()

    if args.input:
        src = Path(args.input)
        dst = Path(args.output) if args.output else src
        patch_file(src, dst)
    else:
        for target in TARGETS:
            if target.exists():
                patch_file(target, target)
            else:
                print(f"  [SKIP] {target.name} not found")


if __name__ == "__main__":
    main()
