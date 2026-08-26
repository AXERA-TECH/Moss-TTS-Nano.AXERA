#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


RESULT_RE = re.compile(
    r"^\[chunk (\d+) result\] generated_frames=(\d+) audio_duration=([0-9.]+)s "
    r"infer_time=([0-9.]+)s kv_init=([0-9.]+)s$"
)
STOP_RE = re.compile(r"^\[chunk (\d+) gen\] frame (\d+) should_continue=false$")
PAD_STOP_RE = re.compile(r"^\[chunk (\d+) gen\] (\d+) consecutive all-pad frames, stop$")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a persistent-runtime quality batch.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    results: dict[int, dict[str, object]] = {}
    stops: dict[int, str] = {}
    for line in args.log.read_text(encoding="utf-8", errors="replace").splitlines():
        match = RESULT_RE.match(line)
        if match:
            index = int(match.group(1))
            results[index] = {
                "frames": int(match.group(2)),
                "audio_duration": float(match.group(3)),
                "infer_time": float(match.group(4)),
                "kv_init": float(match.group(5)),
            }
            continue
        match = STOP_RE.match(line)
        if match:
            stops[int(match.group(1))] = f"model@{match.group(2)}"
            continue
        match = PAD_STOP_RE.match(line)
        if match:
            stops[int(match.group(1))] = f"all_pad@{match.group(2)}"

    lines = [
        "index\tid\ttokens\tframes\tduration_s\tinfer_s\trtf\tstop\twav\ttext"
    ]
    for case in manifest["cases"]:
        index = int(case["index"])
        result = results.get(index)
        if result is None:
            lines.append(
                f"{index}\t{case['id']}\t{case['text_tokens']}\tMISSING\t\t\t\tERROR\t\t{case['text']}"
            )
            continue
        frames = int(result["frames"])
        duration = float(result["audio_duration"])
        infer_time = float(result["infer_time"])
        rtf = infer_time / duration if duration > 0 else float("inf")
        stop = stops.get(index, "MAX_FRAMES")
        wav = args.wav_dir / str(case["wav"])
        lines.append(
            f"{index}\t{case['id']}\t{case['text_tokens']}\t{frames}\t{duration:.3f}\t"
            f"{infer_time:.3f}\t{rtf:.4f}\t{stop}\t{wav}\t{case['text']}"
        )
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
