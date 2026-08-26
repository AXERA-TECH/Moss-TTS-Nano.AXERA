#!/usr/bin/env python3
"""Write model-relative runtime paths for a freshly exported static TTS directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--codec-dir-name", required=True)
    args = parser.parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve()
    path = model_dir / "browser_poc_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["model_files"]["tts_meta"] = "tts_browser_onnx_meta.json"
    payload["model_files"]["codec_meta"] = f"../{args.codec_dir_name}/codec_browser_onnx_meta.json"
    payload["model_files"]["tokenizer_model"] = "tokenizer.model"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
