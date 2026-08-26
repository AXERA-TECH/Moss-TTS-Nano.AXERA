#!/usr/bin/env python3
"""Collect Pulsar2 precision and NPU-cycle evidence without accepting failures silently."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


WORK_DIR = Path(__file__).resolve().parent


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def first_low_precision(path: Path) -> str | None:
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        values = re.findall(r"(?:cosine|similarity)\D*(0\.\d+|1(?:\.0+)?)", line, flags=re.I)
        if values and float(values[-1]) < 0.98:
            return line.strip()
    return None


def main() -> None:
    manifest = read_json(WORK_DIR / "model_manifest.json")
    if manifest is None:
        raise SystemExit("model_manifest.json is missing; run generate_quant_configs.py first")
    models = []
    for model in manifest["models"]:
        key = model["model_key"]
        build_dir = WORK_DIR / "builds" / key
        context = read_json(build_dir / "build_context.json") or {}
        precision_path = build_dir / "quant" / "debug" / "precision_analysis_table.txt"
        logs = sorted(build_dir.glob("build_check*.log"))
        log_tail = ""
        if logs:
            log_tail = logs[-1].read_text(encoding="utf-8", errors="replace")[-2000:]
        models.append({
            "model_key": key,
            "build_status": context.get("code", "not_built"),
            "build_time_sec": context.get("build_time"),
            "estimated_cycles": context.get("subgraphs", [{}])[0].get("npu_graph_info", {}).get("estimated_cycles") if context.get("subgraphs") else None,
            "axmodel": str(build_dir / f"{key}.axmodel") if (build_dir / f"{key}.axmodel").exists() else None,
            "precision_table": str(precision_path) if precision_path.exists() else None,
            "first_cosine_below_0_98": first_low_precision(precision_path),
            "last_log_lines": log_tail.splitlines()[-8:],
        })
    reports = WORK_DIR / "reports"
    reports.mkdir(exist_ok=True)
    payload = {"profile": manifest["profile"], "models": models}
    (reports / "quant_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# Quantization summary", "", "| Model | Status | Build s | Estimated cycles | First cosine < 0.98 |", "|---|---:|---:|---:|---|"]
    for item in models:
        lines.append("| {model_key} | {build_status} | {build_time_sec} | {estimated_cycles} | {first_cosine_below_0_98} |".format(**item))
    (reports / "quant_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(reports / "quant_summary.json")


if __name__ == "__main__":
    main()
