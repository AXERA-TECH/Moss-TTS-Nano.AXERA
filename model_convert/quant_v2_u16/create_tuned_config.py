#!/usr/bin/env python3
"""Create an auditable, narrow mixed-precision variant from a v2 base config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layer-name", action="append", default=[])
    parser.add_argument("--op-type", action="append", default=[])
    parser.add_argument("--quant-setting", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--model-input", help="replace the ONNX input path in the derived config")
    parser.add_argument("--data-type", default="FP32")
    args = parser.parse_args()
    base = Path(args.base_config).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    payload = json.loads(base.read_text(encoding="utf-8"))
    if args.model_input:
        payload["input"] = str(Path(args.model_input).expanduser().resolve())
    layers = list(payload["quant"].get("layer_configs", []))
    new_rules = [{"layer_name": name, "data_type": args.data_type} for name in args.layer_name]
    if args.op_type:
        new_rules.append({"op_types": args.op_type, "data_type": args.data_type})
    if not new_rules:
        if not args.quant_setting and not args.model_input:
            parser.error("provide a layer rule or --quant-setting")
    if new_rules:
        payload["quant"]["layer_configs"] = new_rules + layers
    for item in args.quant_setting:
        if "=" not in item:
            parser.error(f"invalid --quant-setting: {item!r}")
        key, value = item.split("=", 1)
        try:
            payload["quant"][key] = json.loads(value)
        except json.JSONDecodeError:
            payload["quant"][key] = value
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
