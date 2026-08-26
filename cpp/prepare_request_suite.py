#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import sentencepiece as spm


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare an independent request for each quality case.")
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--voice", default="Junhao")
    parser.add_argument("--base-seed", type=int, default=1234)
    parser.add_argument("--max-new-frames", type=int, default=128)
    parser.add_argument("--greedy-prefix-frames", type=int, default=4)
    parser.add_argument("--request-dir", type=Path, required=True)
    parser.add_argument("--output-list", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    config_dir = args.config_dir.expanduser().resolve()
    suite = json.loads(args.suite.expanduser().resolve().read_text(encoding="utf-8"))
    cases = suite.get("cases", [])
    if not cases:
        raise SystemExit("quality suite has no cases")

    browser_manifest = json.loads(
        (config_dir / "browser_poc_manifest.json").read_text(encoding="utf-8")
    )
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(config_dir / browser_manifest["model_files"]["tokenizer_model"])
    )
    prepare_script = Path(__file__).resolve().with_name("prepare_request.py")
    request_dir = args.request_dir.expanduser().resolve()
    request_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    request_paths: list[Path] = []
    for index, case in enumerate(cases):
        case_id = str(case["id"])
        text = str(case["text"])
        seed = int(case.get("seed", args.base_seed + index * 1000003))
        request_path = request_dir / f"{index:03d}_{case_id}.txt"
        subprocess.run(
            [
                sys.executable,
                str(prepare_script),
                "--config-dir", str(config_dir),
                "--text", text,
                "--voice", args.voice,
                "--seed", str(seed),
                "--max-new-frames", str(args.max_new_frames),
                "--greedy-prefix-frames", str(args.greedy_prefix_frames),
                "--output", str(request_path),
            ],
            check=True,
        )
        request_paths.append(request_path)
        records.append(
            {
                "index": index,
                "id": case_id,
                "text": text,
                "text_tokens": len(tokenizer.encode(text, out_type=int)),
                "seed": seed,
                "request": str(request_path),
                "wav": f"sample_{index:03d}.wav",
            }
        )

    output_list = args.output_list.expanduser().resolve()
    output_list.parent.mkdir(parents=True, exist_ok=True)
    output_list.write_text(
        "".join(f"{path}\n" for path in request_paths), encoding="utf-8"
    )
    output_manifest = args.output_manifest.expanduser().resolve()
    output_manifest.write_text(
        json.dumps(
            {
                "format_version": 1,
                "voice": args.voice,
                "max_new_frames": args.max_new_frames,
                "assistant_random_u": "seeded_random",
                "cases": records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(records)} requests: {output_list}")


if __name__ == "__main__":
    main()
