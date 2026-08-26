#!/usr/bin/env python3
"""Verify that PTQ-only ONNX patches preserve outputs on recorded static feeds."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


WORK_DIR = Path(__file__).resolve().parent


SOURCE_PATHS = {
    "tts_prefill": "onnx_export/tts_full8/moss_tts_prefill.onnx",
    "tts_decode_step": "onnx_export/tts_full8/moss_tts_decode_step.onnx",
    "tts_local_decoder": "onnx_export/tts_full8/moss_tts_local_decoder.onnx",
    "tts_local_cached_step": "onnx_export/tts_full8/moss_tts_local_cached_step.onnx",
    "tts_local_fixed_sampled_frame": "onnx_export/tts_full8/moss_tts_local_fixed_sampled_frame.onnx",
    "codec_encode": "onnx_export/codec_static/moss_audio_tokenizer_encode.onnx",
    "codec_decode": "onnx_export/codec_static/moss_audio_tokenizer_decode_full.onnx",
    "codec_decode_step": "onnx_export/codec_static/moss_audio_tokenizer_decode_step.onnx",
}


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / denom)


def main() -> None:
    manifest = json.loads((WORK_DIR / "model_manifest.json").read_text(encoding="utf-8"))
    reports: list[dict[str, Any]] = []
    for spec in manifest["models"]:
        key = spec["model_key"]
        source = WORK_DIR / SOURCE_PATHS[key]
        patched = Path(spec["onnx_path"])
        feeds = {}
        for name in spec["input_names"]:
            sample = WORK_DIR / "calibration" / spec["calibration_group"] / name / "00000.npy"
            if not sample.exists():
                raise FileNotFoundError(sample)
            feeds[name] = np.load(sample)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        src_session = ort.InferenceSession(str(source), sess_options=options, providers=["CPUExecutionProvider"])
        patched_session = ort.InferenceSession(str(patched), sess_options=options, providers=["CPUExecutionProvider"])
        source_feeds = dict(feeds)
        # patch_08 replaces stochastic audio sampling with deterministic
        # argmax and removes this input from PTQ ONNX.  Compare both paths
        # under the same zero-random condition.
        if "audio_random_u" in {item.name for item in src_session.get_inputs()}:
            source_feeds["audio_random_u"] = np.zeros((1, 16), dtype=np.float32)
        src_out = src_session.run(None, source_feeds)
        patched_out = patched_session.run(None, feeds)
        if len(src_out) != len(patched_out):
            raise RuntimeError(f"{key}: output-count mismatch")
        outputs = []
        for idx, (left, right) in enumerate(zip(src_out, patched_out, strict=True)):
            if left.shape != right.shape:
                raise RuntimeError(f"{key}[{idx}]: shape mismatch {left.shape} != {right.shape}")
            outputs.append({
                "index": idx,
                "shape": list(left.shape),
                "cosine": cosine(left, right),
                "max_abs_error": float(np.max(np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)))),
            })
        reports.append({"model_key": key, "source": str(source), "patched": str(patched), "outputs": outputs})
        print(key, "min_cosine=", min(item["cosine"] for item in outputs))
    report_dir = WORK_DIR / "reports"
    report_dir.mkdir(exist_ok=True)
    (report_dir / "onnx_patch_parity.json").write_text(json.dumps({"models": reports}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
