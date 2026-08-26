#!/usr/bin/env python3
"""Compare one recorded feed through ONNX Runtime and AXERA axengine.

The script is intentionally a model-level test, rather than a complete TTS
generation test.  A feed index is loaded independently for every ONNX input,
then that exact feed dictionary is passed unchanged to both runtimes.  This is
important for models with KV-cache inputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = SCRIPT_DIR.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the seven MOSS-TTS ONNX models with their AXERA axmodels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="quant_v2_u16 directory containing ptq_onnx/, axmodels/ and calibration/",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=SCRIPT_DIR / "models.json",
        help="comparison model manifest",
    )
    parser.add_argument(
        "--sample-index",
        default="0",
        help="one or more recorded feed indices, for example 0 or 0,1,5",
    )
    parser.add_argument(
        "--all-samples",
        action="store_true",
        help="test every index shared by all inputs of each selected model",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="model_keys",
        help="only test this model key; can be given more than once",
    )
    parser.add_argument(
        "--min-cosine",
        type=float,
        default=0.98,
        help="non-zero exit if any output cosine is below this value",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="directory for JSON/CSV reports; default: <work-dir>/reports/board_compare",
    )
    return parser.parse_args()


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Comparison manifest not found: {path}") from exc
    if not isinstance(data.get("models"), list):
        raise ValueError(f"Invalid manifest {path}: missing models list")
    return data


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def sample_filename(index: int) -> str:
    if index < 0:
        raise ValueError(f"sample index must be non-negative, got {index}")
    return f"{index:05d}.npy"


def parse_sample_indices(value: str) -> list[int]:
    values: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            index = int(token)
        except ValueError as exc:
            raise ValueError(f"Invalid --sample-index value: {token!r}") from exc
        if index < 0:
            raise ValueError(f"sample index must be non-negative, got {index}")
        if index not in values:
            values.append(index)
    if not values:
        raise ValueError("--sample-index must contain at least one integer")
    return values


def existing_indices(work_dir: Path, spec: Mapping[str, Any]) -> list[int]:
    group = str(spec["calibration_group"])
    names = [str(name) for name in spec["input_names"]]
    index_sets: list[set[int]] = []
    for name in names:
        directory = work_dir / "calibration" / group / name
        if not directory.is_dir():
            raise FileNotFoundError(f"Input directory not found for {spec['model_key']}: {directory}")
        indices: set[int] = set()
        for path in directory.glob("*.npy"):
            try:
                indices.add(int(path.stem))
            except ValueError:
                continue
        if not indices:
            raise FileNotFoundError(f"No .npy feeds found for {spec['model_key']} input {name}: {directory}")
        index_sets.append(indices)
    common = set.intersection(*index_sets)
    if not common:
        raise RuntimeError(f"{spec['model_key']}: no common feed index across all model inputs")
    return sorted(common)


def load_feeds(work_dir: Path, spec: Mapping[str, Any], index: int) -> dict[str, np.ndarray]:
    filename = sample_filename(index)
    group = str(spec["calibration_group"])
    feeds: dict[str, np.ndarray] = {}
    for name in spec["input_names"]:
        name = str(name)
        path = work_dir / "calibration" / group / name / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"{spec['model_key']}: input {name!r} is missing recorded feed {filename}: {path}"
            )
        value = np.load(path, allow_pickle=False)
        if not isinstance(value, np.ndarray):
            raise TypeError(f"{path} did not contain an ndarray")
        feeds[name] = np.ascontiguousarray(value)
    return feeds


def import_runtimes() -> tuple[Any, Any]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required on the board. Install the target-architecture ONNX Runtime wheel."
        ) from exc
    try:
        import axengine as axe
    except ImportError as exc:
        raise RuntimeError(
            "axengine is required on the board. Install the matching pyaxengine wheel and AXERA runtime."
        ) from exc
    return ort, axe


def tensor_name(value: Any, fallback: str) -> str:
    if isinstance(value, Mapping):
        name = value.get("name")
    else:
        name = getattr(value, "name", None)
    return str(name) if name else fallback


def normalize_ax_outputs(outputs: Any, onnx_output_names: Sequence[str]) -> list[np.ndarray]:
    if isinstance(outputs, Mapping):
        missing = [name for name in onnx_output_names if name not in outputs]
        if missing:
            raise RuntimeError(f"axengine returned a dict but is missing outputs: {missing}")
        return [np.asarray(outputs[name]) for name in onnx_output_names]
    if isinstance(outputs, np.ndarray):
        return [outputs]
    return [np.asarray(item) for item in outputs]


def cosine(reference: np.ndarray, actual: np.ndarray) -> float | None:
    if reference.shape != actual.shape:
        return None
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    got = np.asarray(actual, dtype=np.float64).reshape(-1)
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(got))):
        return None
    denominator = float(np.linalg.norm(ref) * np.linalg.norm(got))
    if denominator == 0.0:
        return 1.0 if np.array_equal(ref, got) else 0.0
    return float(np.dot(ref, got) / denominator)


def compare_tensor(name: str, reference: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(reference)
    got = np.asarray(actual)
    record: dict[str, Any] = {
        "output_name": name,
        "onnx_shape": list(ref.shape),
        "axmodel_shape": list(got.shape),
        "onnx_dtype": str(ref.dtype),
        "axmodel_dtype": str(got.dtype),
        "cosine": cosine(ref, got),
    }
    if ref.shape != got.shape:
        record.update({"max_abs_error": None, "mse": None, "exact_match_rate": None})
        return record

    ref64 = np.asarray(ref, dtype=np.float64)
    got64 = np.asarray(got, dtype=np.float64)
    finite = bool(np.all(np.isfinite(ref64)) and np.all(np.isfinite(got64)))
    record["finite"] = finite
    if finite:
        difference = ref64 - got64
        record["max_abs_error"] = float(np.max(np.abs(difference))) if difference.size else 0.0
        record["mse"] = float(np.mean(np.square(difference))) if difference.size else 0.0
    else:
        record.update({"max_abs_error": None, "mse": None})
    record["exact_match_rate"] = float(np.mean(ref == got)) if ref.size else 1.0
    return record


def run_one(
    ort: Any,
    axe: Any,
    work_dir: Path,
    spec: Mapping[str, Any],
    index: int,
    min_cosine: float,
) -> dict[str, Any]:
    key = str(spec["model_key"])
    onnx_path = resolve(work_dir, str(spec["onnx_path"]))
    axmodel_path = resolve(work_dir, str(spec["axmodel_path"]))
    if not onnx_path.is_file():
        raise FileNotFoundError(f"{key}: ONNX not found: {onnx_path}")
    if not axmodel_path.is_file():
        raise FileNotFoundError(f"{key}: axmodel not found: {axmodel_path}")

    feeds = load_feeds(work_dir, spec, index)
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    onnx_load_start = time.perf_counter()
    onnx_session = ort.InferenceSession(
        str(onnx_path), sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    onnx_load_ms = (time.perf_counter() - onnx_load_start) * 1000.0
    onnx_input_names = [item.name for item in onnx_session.get_inputs()]
    expected_input_names = [str(name) for name in spec["input_names"]]
    if onnx_input_names != expected_input_names:
        raise RuntimeError(
            f"{key}: manifest input order differs from ONNX interface\n"
            f"  manifest: {expected_input_names}\n  onnx: {onnx_input_names}"
        )

    ax_load_start = time.perf_counter()
    ax_session = axe.InferenceSession(str(axmodel_path))
    ax_load_ms = (time.perf_counter() - ax_load_start) * 1000.0
    try:
        ax_inputs = ax_session.get_inputs()
        if ax_inputs:
            ax_input_names = [tensor_name(item, expected_input_names[i]) for i, item in enumerate(ax_inputs)]
            if ax_input_names != expected_input_names:
                raise RuntimeError(
                    f"{key}: axmodel input order differs from ONNX interface\n"
                    f"  axmodel: {ax_input_names}\n  onnx: {expected_input_names}"
                )
    except AttributeError:
        pass

    onnx_run_start = time.perf_counter()
    onnx_outputs = [np.asarray(item) for item in onnx_session.run(None, feeds)]
    onnx_run_ms = (time.perf_counter() - onnx_run_start) * 1000.0
    ax_run_start = time.perf_counter()
    ax_outputs = normalize_ax_outputs(ax_session.run(None, feeds), [item.name for item in onnx_session.get_outputs()])
    ax_run_ms = (time.perf_counter() - ax_run_start) * 1000.0

    onnx_output_names = [item.name for item in onnx_session.get_outputs()]
    if len(onnx_outputs) != len(ax_outputs):
        raise RuntimeError(f"{key}: output-count mismatch: ONNX={len(onnx_outputs)} axmodel={len(ax_outputs)}")
    try:
        raw_ax_outputs = ax_session.get_outputs()
        ax_output_names = [tensor_name(item, onnx_output_names[i]) for i, item in enumerate(raw_ax_outputs)]
    except AttributeError:
        ax_output_names = list(onnx_output_names)

    output_records: list[dict[str, Any]] = []
    passed = True
    for position, (name, reference, actual) in enumerate(zip(onnx_output_names, onnx_outputs, ax_outputs, strict=True)):
        record = compare_tensor(name, reference, actual)
        record["output_index"] = position
        record["axmodel_output_name"] = ax_output_names[position] if position < len(ax_output_names) else None
        output_records.append(record)
        value = record["cosine"]
        if value is None or value < min_cosine:
            passed = False

    cosines = [record["cosine"] for record in output_records if record["cosine"] is not None]
    return {
        "model_key": key,
        "sample_index": index,
        "passed": passed,
        "min_cosine": min(cosines) if cosines else None,
        "onnx_path": str(onnx_path),
        "axmodel_path": str(axmodel_path),
        "timing_ms": {
            "onnx_session_load": onnx_load_ms,
            "axmodel_session_load": ax_load_ms,
            "onnx_inference": onnx_run_ms,
            "axmodel_inference": ax_run_ms,
        },
        "outputs": output_records,
    }


def write_reports(report_dir: Path, report: Mapping[str, Any]) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "onnx_axmodel_compare.json"
    csv_path = report_dir / "onnx_axmodel_compare.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fieldnames = [
        "model_key", "sample_index", "passed", "min_cosine", "output_index", "output_name",
        "axmodel_output_name", "cosine", "exact_match_rate", "max_abs_error", "mse",
        "onnx_shape", "axmodel_shape", "onnx_dtype", "axmodel_dtype",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model in report["models"]:
            for output in model.get("outputs", []):
                row = {name: model.get(name) for name in ("model_key", "sample_index", "passed", "min_cosine")}
                row.update(output)
                row["onnx_shape"] = "x".join(map(str, output["onnx_shape"]))
                row["axmodel_shape"] = "x".join(map(str, output["axmodel_shape"]))
                writer.writerow({name: row.get(name) for name in fieldnames})
    return json_path, csv_path


def print_model_summary(model: Mapping[str, Any], threshold: float) -> None:
    state = "PASS" if model["passed"] else "FAIL"
    min_cosine = model["min_cosine"]
    cosine_text = "N/A" if min_cosine is None else f"{min_cosine:.8f}"
    timing = model["timing_ms"]
    print(
        f"[{state}] {model['model_key']} sample={model['sample_index']:05d} "
        f"min_cosine={cosine_text} threshold={threshold:.8f} "
        f"onnx={timing['onnx_inference']:.2f}ms axmodel={timing['axmodel_inference']:.2f}ms"
    )
    for output in model["outputs"]:
        cosine_value = output["cosine"]
        cosine_text = "N/A" if cosine_value is None else f"{cosine_value:.8f}"
        exact = output.get("exact_match_rate")
        exact_text = "N/A" if exact is None else f"{exact:.6f}"
        print(
            f"  [{output['output_index']:02d}] {output['output_name']}: "
            f"cosine={cosine_text} exact={exact_text} "
            f"max_abs={output.get('max_abs_error')}"
        )


def main() -> int:
    args = parse_args()
    work_dir = args.work_dir.expanduser().resolve()
    manifest = load_manifest(args.manifest.expanduser().resolve())
    selected = [spec for spec in manifest["models"] if not args.model_keys or spec["model_key"] in args.model_keys]
    if not selected:
        raise ValueError(f"No models selected. Known keys: {[item['model_key'] for item in manifest['models']]}")
    unknown = set(args.model_keys or []) - {str(item["model_key"]) for item in manifest["models"]}
    if unknown:
        raise ValueError(f"Unknown --model value(s): {sorted(unknown)}")

    ort, axe = import_runtimes()
    requested_indices = parse_sample_indices(args.sample_index)
    models: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for spec in selected:
        indices = existing_indices(work_dir, spec) if args.all_samples else requested_indices
        for index in indices:
            try:
                result = run_one(ort, axe, work_dir, spec, index, args.min_cosine)
                models.append(result)
                print_model_summary(result, args.min_cosine)
            except Exception as exc:
                error = {"model_key": spec["model_key"], "sample_index": index, "error": str(exc)}
                errors.append(error)
                print(f"[ERROR] {spec['model_key']} sample={index:05d}: {exc}", file=sys.stderr)

    passed = not errors and all(model["passed"] for model in models)
    report = {
        "work_dir": str(work_dir),
        "manifest": str(args.manifest.expanduser().resolve()),
        "min_cosine_threshold": args.min_cosine,
        "all_samples": bool(args.all_samples),
        "models": models,
        "errors": errors,
        "passed": passed,
    }
    report_dir = args.report_dir or work_dir / "reports" / "board_compare"
    json_path, csv_path = write_reports(report_dir.expanduser().resolve(), report)
    print(f"Report JSON: {json_path}")
    print(f"Report CSV:  {csv_path}")
    print("Overall: " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[FATAL] {exc}", file=sys.stderr)
        raise SystemExit(2)
