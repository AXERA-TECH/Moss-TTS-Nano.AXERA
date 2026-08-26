#!/usr/bin/env python3
"""Run the upstream PTQ ONNX patcher while keeping all v2 artifacts local."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts-full8-dir", required=True)
    parser.add_argument("--codec-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    work_dir = Path(__file__).resolve().parent
    convert_root = work_dir.parents[1]
    sys.path.insert(0, str(convert_root / "model_convert"))
    import prepare_onnx  # type: ignore[import-not-found]

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # The upstream patcher intentionally keeps its implementation and patches in
    # the conversion project.  Only this output root is redirected for v2.
    prepare_onnx.ONNX_OUT_DIR = output_dir
    old_argv = sys.argv
    sys.argv = [
        str(convert_root / "model_convert" / "prepare_onnx.py"),
        "--tts-full8-dir", str(Path(args.tts_full8_dir).expanduser().resolve()),
        "--codec-sim-dir", str(Path(args.codec_dir).expanduser().resolve()),
    ]
    if args.force:
        sys.argv.append("--force")
    try:
        prepare_onnx.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
