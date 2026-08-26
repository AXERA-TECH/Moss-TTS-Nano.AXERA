#!/usr/bin/env python3
"""Compare INT8 static320 candidates with FP32 on real decoder feeds."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


WORK_DIR = Path(__file__).resolve().parent


def session(path: Path, threads: int) -> tuple[ort.InferenceSession, float]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    started = time.perf_counter()
    result = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return result, time.perf_counter() - started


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


def load_feed(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.ascontiguousarray(archive[name]) for name in archive.files}


def selected_records(records: list[dict[str, object]], count: int) -> list[dict[str, object]]:
    if count <= 0 or count >= len(records):
        return records
    indices = np.linspace(0, len(records) - 1, num=count, dtype=np.int32)
    return [records[int(index)] for index in indices]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibration_dir = WORK_DIR / "calibration"
    calibration = json.loads(
        (calibration_dir / "calibration_manifest.json").read_text(encoding="utf-8")
    )
    records = selected_records(list(calibration["feeds"]), args.samples)
    model_paths = {
        "fp32": WORK_DIR / "onnx" / "fp32_newkv" / "moss_tts_decode_step.onnx",
        "int8_qdq": WORK_DIR / "onnx" / "int8_qdq" / "moss_tts_decode_step.onnx",
        "int8_qoperator": WORK_DIR
        / "onnx"
        / "int8_qoperator"
        / "moss_tts_decode_step.onnx",
    }
    sessions = {}
    load_times = {}
    for name, path in model_paths.items():
        sessions[name], load_times[name] = session(path, args.threads)
        print(f"loaded {name} in {load_times[name]:.3f}s")

    first_feed = load_feed(calibration_dir / records[0]["file"])
    for name, model_session in sessions.items():
        for _ in range(args.warmup):
            model_session.run(None, first_feed)

    candidate_reports: dict[str, object] = {}
    for candidate_name in ("int8_qdq", "int8_qoperator"):
        sample_reports: list[dict[str, object]] = []
        fp32_run_s = 0.0
        candidate_run_s = 0.0
        all_output_metrics: list[dict[str, float]] = []
        hidden_metrics: list[dict[str, float]] = []
        for record in records:
            feed = load_feed(calibration_dir / record["file"])
            started = time.perf_counter()
            reference = sessions["fp32"].run(None, feed)
            fp32_run_s += time.perf_counter() - started
            started = time.perf_counter()
            candidate = sessions[candidate_name].run(None, feed)
            candidate_run_s += time.perf_counter() - started
            output_metrics = [
                metrics(ref, cand)
                for ref, cand in zip(reference, candidate, strict=True)
            ]
            hidden_metrics.append(output_metrics[0])
            all_output_metrics.extend(output_metrics)
            sample_reports.append(
                {
                    "feed": record["file"],
                    "id": record["id"],
                    "decode_step": record["decode_step"],
                    "past_valid_length": record["past_valid_length"],
                    "global_hidden": output_metrics[0],
                    "min_output_cosine": min(item["cosine"] for item in output_metrics),
                    "max_output_abs": max(item["max_abs"] for item in output_metrics),
                }
            )
        candidate_reports[candidate_name] = {
            "sample_count": len(records),
            "global_hidden_min_cosine": min(item["cosine"] for item in hidden_metrics),
            "global_hidden_mean_cosine": float(
                np.mean([item["cosine"] for item in hidden_metrics])
            ),
            "all_outputs_min_cosine": min(item["cosine"] for item in all_output_metrics),
            "all_outputs_max_abs": max(item["max_abs"] for item in all_output_metrics),
            "fp32_avg_ms": fp32_run_s * 1000.0 / len(records),
            "candidate_avg_ms": candidate_run_s * 1000.0 / len(records),
            "host_speedup": fp32_run_s / candidate_run_s,
            "samples": sample_reports,
        }
        report = candidate_reports[candidate_name]
        print(
            f"[{candidate_name}] hidden_min={report['global_hidden_min_cosine']:.6f} "
            f"all_min={report['all_outputs_min_cosine']:.6f} "
            f"fp32={report['fp32_avg_ms']:.2f}ms int8={report['candidate_avg_ms']:.2f}ms "
            f"speedup={report['host_speedup']:.3f}x"
        )

    payload = {
        "models": {name: str(path) for name, path in model_paths.items()},
        "threads": args.threads,
        "warmup": args.warmup,
        "load_s": load_times,
        "selected_feeds": [record["file"] for record in records],
        "candidates": candidate_reports,
    }
    report_path = WORK_DIR / "reports" / "int8_step_validation.json"
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
