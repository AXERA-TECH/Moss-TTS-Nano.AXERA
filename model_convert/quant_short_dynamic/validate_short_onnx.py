#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64).reshape(-1)
    y = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denom) if denom else float(np.array_equal(x, y))


def main() -> None:
    work_dir = Path(__file__).resolve().parent
    moss_root = work_dir.parents[2]
    optimized = moss_root / "MOSS-TTS-Nano.AXERA.Optimized"
    reference_prefill = optimized / "models" / "onnxmodels" / "patched_moss_tts_prefill_finite_mask.onnx"
    candidate_prefill = work_dir / "onnxsim" / "tts_short_256" / "moss_tts_prefill.onnx"
    candidate_decode = work_dir / "onnxsim" / "tts_short_256" / "moss_tts_decode_step.onnx"
    reference_decode = moss_root / "MOSS-TTS-Nano" / "models" / "onnxsim-dynamic-tts" / "moss_tts_decode_step.onnx"
    calibration_manifest = json.loads(
        (work_dir / "calibration" / "calibration_manifest.json").read_text(encoding="utf-8")
    )
    actual_len = int(calibration_manifest["samples"][0]["actual_len"])
    input_short = np.load(work_dir / "calibration" / "prefill" / "input_ids" / "00000.npy")
    mask_short = np.load(work_dir / "calibration" / "prefill" / "attention_mask" / "00000.npy")
    pad_rows = np.repeat(input_short[:, -1:, :], 256, axis=1)
    input_full = np.concatenate([input_short, pad_rows], axis=1)
    mask_full = np.concatenate([mask_short, np.zeros((1, 256), dtype=np.int32)], axis=1)

    ref_outputs = session(reference_prefill).run(
        None, {"input_ids": input_full, "attention_mask": mask_full}
    )
    cand_outputs = session(candidate_prefill).run(
        None, {"input_ids": input_short, "attention_mask": mask_short}
    )
    if len(ref_outputs) != 25 or len(cand_outputs) != 25:
        raise RuntimeError("unexpected prefill output count")

    comparisons: list[dict[str, object]] = []
    for index, (reference, candidate) in enumerate(zip(ref_outputs, cand_outputs, strict=True)):
        ref_valid = reference[:, :actual_len]
        cand_valid = candidate[:, :actual_len]
        comparisons.append({
            "index": index,
            "cosine": cosine(ref_valid, cand_valid),
            "max_abs": float(np.max(np.abs(ref_valid - cand_valid))),
            "candidate_shape": list(candidate.shape),
        })

    next_row = np.asarray(input_short[:, actual_len - 1 : actual_len, :], dtype=np.int32)
    dynamic_feed: dict[str, np.ndarray] = {
        "input_ids": next_row,
        "past_valid_lengths": np.asarray([actual_len], dtype=np.int32),
    }
    for layer in range(12):
        dynamic_feed[f"past_key_{layer}"] = cand_outputs[1 + layer * 2][:, :actual_len]
        dynamic_feed[f"past_value_{layer}"] = cand_outputs[2 + layer * 2][:, :actual_len]
    candidate_dynamic_outputs = session(candidate_decode).run(None, dynamic_feed)
    reference_dynamic_outputs = session(reference_decode).run(None, dynamic_feed)
    decode_comparisons = [
        {
            "index": index,
            "cosine": cosine(reference, candidate),
            "max_abs": float(np.max(np.abs(reference - candidate))),
            "shape": list(candidate.shape),
        }
        for index, (reference, candidate) in enumerate(
            zip(reference_dynamic_outputs, candidate_dynamic_outputs, strict=True)
        )
    ]

    result = {
        "actual_len": actual_len,
        "reference_prefill": str(reference_prefill),
        "candidate_prefill": str(candidate_prefill),
        "prefill_valid_prefix": comparisons,
        "reference_dynamic_decode": str(reference_decode),
        "candidate_dynamic_decode": str(candidate_decode),
        "dynamic_decode": decode_comparisons,
        "prefill_min_cosine": min(float(item["cosine"]) for item in comparisons),
        "decode_min_cosine": min(float(item["cosine"]) for item in decode_comparisons),
    }
    output = work_dir / "reports" / "onnx_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "actual_len": actual_len,
        "prefill_min_cosine": result["prefill_min_cosine"],
        "decode_min_cosine": result["decode_min_cosine"],
        "report": str(output),
    }, indent=2))
    if result["prefill_min_cosine"] < 0.999 or result["decode_min_cosine"] < 0.999:
        raise SystemExit("short ONNX validation failed")


if __name__ == "__main__":
    main()
