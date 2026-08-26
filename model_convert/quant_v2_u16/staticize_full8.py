#!/usr/bin/env python3
"""Invoke the upstream staticizer with the v2 Range-based KV-mask patch."""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    work_dir = Path(__file__).resolve().parent
    convert_root = work_dir.parents[1]
    sys.path.insert(0, str(convert_root / "model_convert"))
    import export_full8_static_onnx  # type: ignore[import-not-found]
    from patch_static_kv_mask_range import patch_model

    export_full8_static_onnx._patch_kv_mask = patch_model
    export_full8_static_onnx.main()


if __name__ == "__main__":
    main()
