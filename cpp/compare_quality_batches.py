#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


DECODE_RE = re.compile(
    r"^ session decode_onnx\s+calls=\s*(\d+) total=([0-9.]+)s "
    r"onnx_cpu_run=([0-9.]+)s$"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_stats(path: Path) -> tuple[int, float, float]:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = DECODE_RE.match(line)
        if match:
            return int(match.group(1)), float(match.group(2)), float(match.group(3))
    raise RuntimeError(f"decode timing not found: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and optimized quality batches.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = args.baseline.expanduser().resolve()
    candidate = args.candidate.expanduser().resolve()
    base_manifest = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
    cand_manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
    if [case["id"] for case in base_manifest["cases"]] != [
        case["id"] for case in cand_manifest["cases"]
    ]:
        raise SystemExit("batch case IDs do not match")

    base_calls, base_total, base_run = decode_stats(baseline / "batch.log")
    cand_calls, cand_total, cand_run = decode_stats(candidate / "batch.log")
    wav_results: list[dict[str, object]] = []
    for case in cand_manifest["cases"]:
        wav_name = str(case["wav"])
        base_wav = baseline / "wavs" / wav_name
        cand_wav = candidate / "wavs" / wav_name
        base_hash = sha256(base_wav)
        cand_hash = sha256(cand_wav)
        wav_results.append(
            {
                "id": case["id"],
                "equal": base_hash == cand_hash,
                "baseline_sha256": base_hash,
                "candidate_sha256": cand_hash,
            }
        )

    base_token_hash = sha256(baseline / "all.tokens.txt")
    cand_token_hash = sha256(candidate / "all.tokens.txt")
    result = {
        "baseline": str(baseline),
        "candidate": str(candidate),
        "tokens_equal": base_token_hash == cand_token_hash,
        "baseline_tokens_sha256": base_token_hash,
        "candidate_tokens_sha256": cand_token_hash,
        "all_wavs_equal": all(item["equal"] for item in wav_results),
        "wav_results": wav_results,
        "baseline_decode_calls": base_calls,
        "candidate_decode_calls": cand_calls,
        "baseline_decode_total_sec": base_total,
        "candidate_decode_total_sec": cand_total,
        "baseline_decode_run_sec": base_run,
        "candidate_decode_run_sec": cand_run,
        "baseline_decode_avg_ms": base_run * 1000.0 / base_calls,
        "candidate_decode_avg_ms": cand_run * 1000.0 / cand_calls,
    }
    result["decode_speedup"] = (
        result["baseline_decode_avg_ms"] / result["candidate_decode_avg_ms"]
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["tokens_equal"] or not result["all_wavs_equal"]:
        raise SystemExit("quality batch outputs differ")


if __name__ == "__main__":
    main()
