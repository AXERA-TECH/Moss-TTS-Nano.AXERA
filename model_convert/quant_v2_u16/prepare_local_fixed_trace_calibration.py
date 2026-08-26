#!/usr/bin/env python3
"""Build a stratified local-fixed calibration set augmented with golden-trace feeds."""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np


BASE_INPUT_NAMES = ("global_hidden", "repetition_seen_mask", "assistant_random_u")


def parse_args() -> argparse.Namespace:
    work_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=work_dir)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=work_dir / "calibration" / "local_fixed_sampled_frame_trace24",
    )
    parser.add_argument("--base-samples", type=int, default=21)
    parser.add_argument(
        "--include-audio-random-u",
        action="store_true",
        help="also package the fourth input used by the unpatched sampled local-fixed graph",
    )
    parser.add_argument(
        "--trace-samples",
        type=int,
        default=None,
        help="number of leading trace samples to prepend; default: all, use 0 for a trace-independent set",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    work_dir = args.work_dir.expanduser().resolve()
    trace_dir = args.trace_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    base_dir = work_dir / "calibration" / "local_fixed_sampled_frame"
    input_names = BASE_INPUT_NAMES + (("audio_random_u",) if args.include_audio_random_u else ())

    trace_steps = sorted((trace_dir / "local_fixed").glob("*/inputs"))
    if args.trace_samples is not None:
        if args.trace_samples < 0:
            raise ValueError("--trace-samples must be non-negative")
        trace_steps = trace_steps[: args.trace_samples]
    if args.trace_samples != 0 and not trace_steps:
        raise FileNotFoundError(f"No local-fixed trace inputs found under {trace_dir}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing calibration directory: {output_dir}")
    if args.base_samples < 1:
        raise ValueError("--base-samples must be positive")

    base_files = sorted((base_dir / input_names[0]).glob("*.npy"))
    if len(base_files) < args.base_samples:
        raise ValueError(f"Requested {args.base_samples} base samples, only found {len(base_files)}")
    base_indices = np.linspace(0, len(base_files) - 1, num=args.base_samples, dtype=np.int64).tolist()

    manifest: dict[str, object] = {
        "kind": "moss_tts_local_fixed_trace_augmented_calibration",
        "trace_dir": str(trace_dir),
        "base_dir": str(base_dir),
        "trace_samples": len(trace_steps),
        "base_sample_indices": [int(index) for index in base_indices],
        "total_samples": len(trace_steps) + len(base_indices),
        "inputs": {},
    }

    for input_name in input_names:
        input_dir = output_dir / input_name
        input_dir.mkdir(parents=True, exist_ok=False)
        sources: list[tuple[str, Path]] = [
            (f"trace:{step.parent.name}", step / f"{input_name}.npy") for step in trace_steps
        ]
        sources.extend(
            (f"base:{index:05d}", base_dir / input_name / f"{index:05d}.npy")
            for index in base_indices
        )

        entries: list[dict[str, object]] = []
        arrays: list[Path] = []
        expected_shape: tuple[int, ...] | None = None
        expected_dtype: np.dtype | None = None
        for sample_index, (source_kind, source_path) in enumerate(sources):
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            value = np.load(source_path, allow_pickle=False)
            if expected_shape is None:
                expected_shape = value.shape
                expected_dtype = value.dtype
            elif value.shape != expected_shape or value.dtype != expected_dtype:
                raise ValueError(
                    f"{input_name}: inconsistent sample {source_path}: "
                    f"shape={value.shape}, dtype={value.dtype}; expected {expected_shape}, {expected_dtype}"
                )
            output_path = input_dir / f"{sample_index:05d}.npy"
            np.save(output_path, value)
            arrays.append(output_path)
            entries.append(
                {
                    "file": str(output_path.relative_to(output_dir)),
                    "source": source_kind,
                    "source_file": str(source_path),
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "min": float(np.min(value)) if value.size else None,
                    "max": float(np.max(value)) if value.size else None,
                }
            )

        tar_path = output_dir / f"{input_name}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as archive:
            for array_path in arrays:
                archive.add(array_path, arcname=f"{input_name}/{array_path.name}")
        manifest["inputs"][input_name] = {
            "archive": str(tar_path),
            "count": len(entries),
            "entries": entries,
        }

    manifest_path = output_dir / "calibration_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Calibration samples: {manifest['total_samples']}")
    print(f"Base indices: {base_indices}")
    print(f"Output: {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
