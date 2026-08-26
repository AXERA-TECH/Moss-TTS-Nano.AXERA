#!/usr/bin/env python3
"""Validate static320 FP32 decode against the validated dynamic decode."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


WORK_DIR = Path(__file__).resolve().parent
CONVERT_ROOT = WORK_DIR.parents[1]
DEFAULT_DYNAMIC = (
    CONVERT_ROOT
    / "model_convert"
    / "quant_short_dynamic"
    / "onnxsim"
    / "tts_short_256"
    / "moss_tts_decode_step.onnx"
)
DEFAULT_PREFILL = DEFAULT_DYNAMIC.parent / "moss_tts_prefill.onnx"
DEFAULT_CALIBRATION = (
    CONVERT_ROOT
    / "model_convert"
    / "quant_short_dynamic"
    / "calibration"
)


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    x = np.asarray(left, dtype=np.float64).reshape(-1)
    y = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denominator == 0.0:
        return float(np.array_equal(x, y))
    return float(np.dot(x, y) / denominator)


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    delta = np.asarray(reference, dtype=np.float64) - np.asarray(candidate, dtype=np.float64)
    return {
        "cosine": cosine(reference, candidate),
        "max_abs": float(np.max(np.abs(delta))),
        "mse": float(np.mean(np.square(delta))),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(
        (DEFAULT_CALIBRATION / "calibration_manifest.json").read_text(encoding="utf-8")
    )
    actual_len = int(manifest["samples"][0]["actual_len"])
    input_ids = np.load(DEFAULT_CALIBRATION / "prefill" / "input_ids" / "00000.npy")
    attention_mask = np.load(
        DEFAULT_CALIBRATION / "prefill" / "attention_mask" / "00000.npy"
    )

    load_started = time.perf_counter()
    sessions = {
        "prefill": session(DEFAULT_PREFILL, args.threads),
        "dynamic": session(DEFAULT_DYNAMIC, args.threads),
        "full": session(
            WORK_DIR / "onnx" / "fp32_full" / "moss_tts_decode_step.onnx",
            args.threads,
        ),
        "newkv": session(
            WORK_DIR / "onnx" / "fp32_newkv" / "moss_tts_decode_step.onnx",
            args.threads,
        ),
    }
    load_sec = time.perf_counter() - load_started
    prefill_outputs = sessions["prefill"].run(
        None, {"input_ids": input_ids, "attention_mask": attention_mask}
    )
    dynamic_past: dict[str, np.ndarray] = {}
    static_past: dict[str, np.ndarray] = {}
    for layer in range(12):
        for kind, output_index in (("key", 1 + layer * 2), ("value", 2 + layer * 2)):
            name = f"past_{kind}_{layer}"
            valid = np.asarray(prefill_outputs[output_index])[:, :actual_len].astype(np.float32)
            dynamic_past[name] = valid
            padded = np.zeros((1, 320, 12, 64), dtype=np.float32)
            padded[:, :actual_len] = valid
            static_past[name] = padded

    rng = np.random.default_rng(args.seed)
    step_reports: list[dict[str, object]] = []
    valid_length = actual_len
    for step in range(args.steps):
        row = np.full((1, 1, 17), 1024, dtype=np.int32)
        row[0, 0, 0] = 9
        row[0, 0, 1:] = rng.integers(0, 1024, size=(16,), dtype=np.int32)
        common = {
            "input_ids": row,
            "past_valid_lengths": np.asarray([valid_length], dtype=np.int32),
        }
        dynamic_outputs = sessions["dynamic"].run(None, {**common, **dynamic_past})
        full_outputs = sessions["full"].run(None, {**common, **static_past})
        new_outputs = sessions["newkv"].run(None, {**common, **static_past})

        report: dict[str, object] = {
            "step": step,
            "past_valid_length": valid_length,
            "global_hidden_full": metrics(dynamic_outputs[0], full_outputs[0]),
            "global_hidden_newkv": metrics(dynamic_outputs[0], new_outputs[0]),
            "kv": [],
        }
        next_dynamic: dict[str, np.ndarray] = {}
        next_static: dict[str, np.ndarray] = {}
        for index in range(24):
            input_name = sessions["dynamic"].get_inputs()[index + 2].name
            dynamic_value = np.asarray(dynamic_outputs[index + 1], dtype=np.float32)
            full_value = np.asarray(full_outputs[index + 1], dtype=np.float32)
            new_value = np.asarray(new_outputs[index + 1], dtype=np.float32)
            dynamic_new = dynamic_value[:, -1:]
            report["kv"].append(
                {
                    "name": input_name,
                    "full_prefix": metrics(dynamic_value[:, :-1], full_value[:, :valid_length]),
                    "full_new_row": metrics(dynamic_new, full_value[:, 320:321]),
                    "newkv_row": metrics(dynamic_new, new_value),
                }
            )
            next_dynamic[input_name] = dynamic_value
            buffer = np.asarray(static_past[input_name]).copy()
            buffer[:, valid_length : valid_length + 1] = new_value
            next_static[input_name] = buffer
        dynamic_past = next_dynamic
        static_past = next_static
        valid_length += 1
        step_reports.append(report)

    all_metrics: list[dict[str, float]] = []
    for report in step_reports:
        all_metrics.append(report["global_hidden_full"])
        all_metrics.append(report["global_hidden_newkv"])
        for item in report["kv"]:
            all_metrics.extend(
                [item["full_prefix"], item["full_new_row"], item["newkv_row"]]
            )
    result = {
        "dynamic": str(DEFAULT_DYNAMIC),
        "static_full": str(
            WORK_DIR / "onnx" / "fp32_full" / "moss_tts_decode_step.onnx"
        ),
        "static_newkv": str(
            WORK_DIR / "onnx" / "fp32_newkv" / "moss_tts_decode_step.onnx"
        ),
        "actual_len": actual_len,
        "steps": args.steps,
        "session_load_s": load_sec,
        "min_cosine": min(item["cosine"] for item in all_metrics),
        "max_abs": max(item["max_abs"] for item in all_metrics),
        "step_reports": step_reports,
    }
    report_path = WORK_DIR / "reports" / "fp32_alignment.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "actual_len": actual_len,
                "steps": args.steps,
                "min_cosine": result["min_cosine"],
                "max_abs": result["max_abs"],
                "report": str(report_path),
            },
            indent=2,
        )
    )
    if result["min_cosine"] < 0.99:
        raise SystemExit("static320 FP32 alignment failed")


if __name__ == "__main__":
    main()
