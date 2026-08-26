#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denom) if denom else float(np.array_equal(x, y))


def create_session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and benchmark new-KV-only decode ONNX.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--optimized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    rng = np.random.default_rng(20260730)
    feed: dict[str, np.ndarray] = {
        "input_ids": np.concatenate(
            [np.asarray([[[9]]], dtype=np.int32), rng.integers(0, 1024, (1, 1, 16), dtype=np.int32)],
            axis=2,
        ),
        "past_valid_lengths": np.asarray([212], dtype=np.int32),
    }
    for layer in range(12):
        feed[f"past_key_{layer}"] = (
            rng.standard_normal((1, 512, 12, 64), dtype=np.float32) * np.float32(0.02)
        )
        feed[f"past_value_{layer}"] = (
            rng.standard_normal((1, 512, 12, 64), dtype=np.float32) * np.float32(0.02)
        )

    reference = create_session(args.reference.expanduser().resolve(), args.threads)
    optimized = create_session(args.optimized.expanduser().resolve(), args.threads)
    ref_outputs = reference.run(None, feed)
    opt_outputs = optimized.run(None, feed)

    comparisons: list[dict[str, object]] = []
    output_names = [item.name for item in optimized.get_outputs()]
    for index, name in enumerate(output_names):
        expected = ref_outputs[index] if index == 0 else ref_outputs[index][:, 512:513, :, :]
        actual = opt_outputs[index]
        comparisons.append(
            {
                "name": name,
                "reference_shape": list(expected.shape),
                "optimized_shape": list(actual.shape),
                "cosine": cosine(expected, actual),
                "max_abs": float(np.max(np.abs(expected - actual))),
                "exact": bool(np.array_equal(expected, actual)),
            }
        )

    def benchmark(session: ort.InferenceSession) -> list[float]:
        session.run(None, feed)
        timings: list[float] = []
        for _ in range(args.runs):
            start = time.perf_counter()
            session.run(None, feed)
            timings.append((time.perf_counter() - start) * 1000.0)
        return timings

    reference_ms = benchmark(reference)
    optimized_ms = benchmark(optimized)
    result = {
        "onnxruntime": ort.__version__,
        "threads": args.threads,
        "runs": args.runs,
        "reference": str(args.reference.expanduser().resolve()),
        "optimized": str(args.optimized.expanduser().resolve()),
        "comparisons": comparisons,
        "reference_ms": reference_ms,
        "optimized_ms": optimized_ms,
        "reference_avg_ms": sum(reference_ms) / len(reference_ms),
        "optimized_avg_ms": sum(optimized_ms) / len(optimized_ms),
    }
    result["speedup"] = result["reference_avg_ms"] / result["optimized_avg_ms"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))

    if not all(item["cosine"] >= 0.999999 for item in comparisons):
        raise SystemExit("new-KV-only validation failed")


if __name__ == "__main__":
    main()
