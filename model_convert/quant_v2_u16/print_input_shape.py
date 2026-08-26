#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path


if len(sys.argv) != 2:
    raise SystemExit("usage: print_input_shape.py <model-key>")
manifest = json.loads((Path(__file__).resolve().parent / "model_manifest.json").read_text())
for model in manifest["models"]:
    if model["model_key"] == sys.argv[1]:
        print(model["input_shapes"])
        raise SystemExit(0)
raise SystemExit(f"unknown model: {sys.argv[1]}")
