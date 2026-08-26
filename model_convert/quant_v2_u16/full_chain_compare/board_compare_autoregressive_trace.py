#!/usr/bin/env python3
"""Board-side axmodel-only evaluation of an ONNX golden autoregressive trace."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import full_chain_compare as common


DEFAULT_WORK_DIR = common.DEFAULT_WORK_DIR


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_array(trace_dir: Path, spec: Mapping[str, Any], label: str) -> np.ndarray:
    path = trace_dir / str(spec["file"])
    if not path.is_file():
        raise FileNotFoundError(f"{label}: missing {path}")
    actual_hash = _sha256(path)
    if actual_hash != spec["sha256"]:
        raise RuntimeError(f"{label}: SHA-256 mismatch for {path}")
    value = np.load(path, allow_pickle=False)
    return np.ascontiguousarray(value)


def _cosine(reference: np.ndarray, actual: np.ndarray) -> float | None:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    got = np.asarray(actual, dtype=np.float64).reshape(-1)
    if ref.shape != got.shape or not (np.all(np.isfinite(ref)) and np.all(np.isfinite(got))):
        return None
    norm = float(np.linalg.norm(ref) * np.linalg.norm(got))
    if norm == 0.0:
        return 1.0 if np.array_equal(ref, got) else 0.0
    return float(np.dot(ref, got) / norm)


def _compare(reference: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(reference)
    got = np.asarray(actual)
    result: dict[str, Any] = {
        "expected_shape": list(ref.shape),
        "actual_shape": list(got.shape),
        "expected_dtype": str(ref.dtype),
        "actual_dtype": str(got.dtype),
        "cosine": _cosine(ref, got),
        "exact_match_rate": None,
        "mse": None,
        "max_abs": None,
    }
    if ref.shape != got.shape:
        return result
    result["exact_match_rate"] = float(np.mean(ref == got)) if ref.size else 1.0
    ref64 = np.asarray(ref, dtype=np.float64)
    got64 = np.asarray(got, dtype=np.float64)
    if np.all(np.isfinite(ref64)) and np.all(np.isfinite(got64)):
        delta = ref64 - got64
        result["mse"] = float(np.mean(np.square(delta))) if delta.size else 0.0
        result["max_abs"] = float(np.max(np.abs(delta))) if delta.size else 0.0
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run axmodels only against an ONNX golden autoregressive trace.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument(
        "--axmodel-dir",
        type=Path,
        default=None,
        help=(
            "optional candidate directory. Each axmodel found here overrides the matching "
            "model in <work-dir>/axmodels; missing models keep using <work-dir>/axmodels"
        ),
    )
    parser.add_argument("--report-dir", type=Path, default=None, help="default: <trace-dir>/board_trace_report")
    parser.add_argument("--min-cosine", type=float, default=0.999, help="flag float records below this value")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    work_dir = args.work_dir.expanduser().resolve()
    trace_dir = args.trace_dir.expanduser().resolve()
    manifest_path = trace_dir / "trace_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("kind") != "moss_tts_autoregressive_onnx_golden_trace":
        raise ValueError(f"Unsupported trace manifest: {manifest_path}")
    if not 0.0 <= args.min_cosine <= 1.0:
        raise ValueError("--min-cosine must be in [0, 1]")
    default_axmodel_dir = work_dir / "axmodels"
    candidate_axmodel_dir = args.axmodel_dir.expanduser().resolve() if args.axmodel_dir else None
    if not default_axmodel_dir.is_dir():
        raise FileNotFoundError(f"default axmodel directory does not exist: {default_axmodel_dir}")
    if candidate_axmodel_dir is not None and not candidate_axmodel_dir.is_dir():
        raise FileNotFoundError(f"--axmodel-dir does not exist: {candidate_axmodel_dir}")
    if args.report_dir:
        report_dir = args.report_dir.expanduser().resolve()
    else:
        stem = datetime.now().strftime("board_trace_report_%Y%m%d_%H%M%S")
        report_dir = trace_dir / stem
        suffix = 1
        while report_dir.exists():
            report_dir = trace_dir / f"{stem}_{suffix:02d}"
            suffix += 1
    report_dir.mkdir(parents=True, exist_ok=False)

    tts_meta = json.loads((work_dir / "onnx_export" / "tts_full8" / "tts_browser_onnx_meta.json").read_text(encoding="utf-8"))
    codec_meta = json.loads((work_dir / "onnx_export" / "codec_static" / "codec_browser_onnx_meta.json").read_text(encoding="utf-8"))
    sessions: dict[str, Any] = {}
    axmodel_paths: dict[str, Path] = {}
    for key in ("prefill", "decode", "local_fixed_sampled_frame"):
        inputs, outputs = common._interface_names(tts_meta, codec_meta, key)
        filename = Path(manifest["axmodels"][key]).name
        candidate_path = candidate_axmodel_dir / filename if candidate_axmodel_dir else None
        path = candidate_path if candidate_path and candidate_path.is_file() else default_axmodel_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"{key}: axmodel missing: {path}")
        sessions[key] = common.AxmodelSession(path, inputs, outputs)
        axmodel_paths[key] = path

    record_reports: list[dict[str, Any]] = []
    failed = False
    first_discrete_mismatch: dict[str, Any] | None = None
    first_low_float: dict[str, Any] | None = None
    for record in manifest["records"]:
        key = str(record["model_key"])
        feeds = {
            name: _load_array(trace_dir, spec, f"{key} step={record.get('step')} input={name}")
            for name, spec in record["inputs"].items()
        }
        begin = time.perf_counter()
        actual_outputs = sessions[key].run(None, feeds)
        elapsed_ms = (time.perf_counter() - begin) * 1000.0
        output_names = [item.name for item in sessions[key].get_outputs()]
        named_actual = dict(zip(output_names, actual_outputs, strict=True))
        outputs: dict[str, Any] = {}
        for name, spec in record["expected"].items():
            expected = _load_array(trace_dir, spec, f"{key} step={record.get('step')} expected={name}")
            comparison = _compare(expected, named_actual[name])
            outputs[name] = comparison
            is_discrete = np.issubdtype(expected.dtype, np.integer)
            if is_discrete:
                if comparison["exact_match_rate"] != 1.0:
                    failed = True
                    if first_discrete_mismatch is None:
                        first_discrete_mismatch = {"model_key": key, "step": record.get("step"), "output": name, **comparison}
            elif comparison["cosine"] is None or float(comparison["cosine"]) < args.min_cosine:
                failed = True
                if first_low_float is None:
                    first_low_float = {"model_key": key, "step": record.get("step"), "output": name, **comparison}
        item = {"model_key": key, "step": record.get("step"), "elapsed_ms": elapsed_ms, "outputs": outputs}
        record_reports.append(item)
        compact = ", ".join(
            f"{name}: exact={result['exact_match_rate']:.6f}" if result["exact_match_rate"] is not None and result["expected_dtype"].startswith(("int", "uint"))
            else f"{name}: cosine={result['cosine']:.8f}" if result["cosine"] is not None else f"{name}: cosine=N/A"
            for name, result in outputs.items()
        )
        print(f"[{key} step={record.get('step')}] {elapsed_ms:.2f}ms {compact}")
    report = {
        "format_version": 1,
        "kind": "moss_tts_board_axmodel_autoregressive_trace_compare",
        "trace_dir": str(trace_dir),
        "default_axmodel_dir": str(default_axmodel_dir),
        "candidate_axmodel_dir": str(candidate_axmodel_dir) if candidate_axmodel_dir else None,
        "axmodel_paths": {key: str(path) for key, path in axmodel_paths.items()},
        "min_cosine": args.min_cosine,
        "records": record_reports,
        "first_low_float": first_low_float,
        "first_discrete_mismatch": first_discrete_mismatch,
        "passed": not failed,
    }
    report_path = report_dir / "autoregressive_trace_compare.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report JSON: {report_path}")
    if first_low_float:
        print("First low float:", json.dumps(first_low_float, ensure_ascii=False))
    if first_discrete_mismatch:
        print("First discrete mismatch:", json.dumps(first_discrete_mismatch, ensure_ascii=False))
    if args.strict and failed:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
