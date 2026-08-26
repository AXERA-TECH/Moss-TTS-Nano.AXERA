#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import sentencepiece as spm


SENTENCE_END = frozenset("。！？.!?")
CLAUSE_END = frozenset("，,；;：:") | SENTENCE_END


def contains_cjk(text: str) -> bool:
    return any(
        "\u3400" <= ch <= "\u9fff"
        or "\u3040" <= ch <= "\u30ff"
        or "\uac00" <= ch <= "\ud7af"
        for ch in text
    )


def prepare_text(text: str) -> str:
    normalized = " ".join(str(text or "").replace("\r", " ").split()).strip()
    if not normalized:
        raise ValueError("text must not be empty")
    if normalized[-1] not in SENTENCE_END:
        normalized += "。" if contains_cjk(normalized) else "."
    return normalized


def split_at_punctuation(text: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    for ch in text:
        current.append(ch)
        if ch in CLAUSE_END:
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current.clear()
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def split_by_token_budget(
    text: str,
    tokenizer: spm.SentencePieceProcessor,
    max_tokens: int,
) -> list[str]:
    remaining = text.strip()
    result: list[str] = []
    while remaining:
        if len(tokenizer.encode(remaining, out_type=int)) <= max_tokens:
            result.append(remaining)
            break
        lo, hi, best = 1, len(remaining), 1
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = remaining[:mid].strip()
            if candidate and len(tokenizer.encode(candidate, out_type=int)) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        cut = best
        for index in range(best - 1, max(-1, best - 24), -1):
            if remaining[index] in CLAUSE_END or remaining[index].isspace():
                cut = index + 1
                break
        piece = remaining[:cut].strip()
        if not piece:
            piece = remaining[:best].strip()
            cut = best
        result.append(piece)
        remaining = remaining[cut:].strip()
    return result


def chunk_text(
    text: str,
    tokenizer: spm.SentencePieceProcessor,
    max_tokens: int,
) -> list[str]:
    prepared = prepare_text(text)
    if max_tokens <= 0 or len(tokenizer.encode(prepared, out_type=int)) <= max_tokens:
        return [prepared]

    atomic: list[str] = []
    for part in split_at_punctuation(prepared):
        if len(tokenizer.encode(part, out_type=int)) <= max_tokens:
            atomic.append(part)
        else:
            atomic.extend(split_by_token_budget(part, tokenizer, max_tokens))

    chunks: list[str] = []
    current = ""
    for part in atomic:
        candidate = current + part if current else part
        if current and len(tokenizer.encode(candidate, out_type=int)) > max_tokens:
            chunks.append(current)
            current = part
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks or [prepared]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split long text and prepare requests for one persistent C++ runtime."
    )
    parser.add_argument("--config-dir", type=Path, required=True)
    text_group = parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text")
    text_group.add_argument("--text-file", type=Path)
    parser.add_argument("--voice", default="Junhao")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-new-frames", type=int, default=128)
    parser.add_argument("--greedy-prefix-frames", type=int, default=4)
    parser.add_argument("--assistant-random-u", type=float, default=None)
    parser.add_argument("--chunk-max-tokens", type=int, default=12)
    parser.add_argument("--request-dir", type=Path, required=True)
    parser.add_argument("--output-list", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, default=None)
    args = parser.parse_args()

    if args.assistant_random_u is not None and not 0.0 <= args.assistant_random_u < 1.0:
        raise SystemExit("--assistant-random-u must be in [0, 1)")
    raw_text = (
        str(args.text)
        if args.text is not None
        else args.text_file.read_text(encoding="utf-8")
    )
    config_dir = args.config_dir.expanduser().resolve()
    manifest = json.loads((config_dir / "browser_poc_manifest.json").read_text("utf-8"))
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(config_dir / manifest["model_files"]["tokenizer_model"])
    )
    chunks = chunk_text(raw_text, tokenizer, int(args.chunk_max_tokens))

    request_dir = args.request_dir.expanduser().resolve()
    request_dir.mkdir(parents=True, exist_ok=True)
    prepare_script = Path(__file__).resolve().with_name("prepare_request.py")
    records: list[dict[str, object]] = []
    request_paths: list[Path] = []
    for index, chunk in enumerate(chunks):
        request_path = request_dir / f"chunk_{index:03d}.txt"
        chunk_seed = int(args.seed) + index * 1000003
        command = [
            sys.executable,
            str(prepare_script),
            "--config-dir",
            str(config_dir),
            "--text",
            chunk,
            "--voice",
            args.voice,
            "--seed",
            str(chunk_seed),
            "--max-new-frames",
            str(args.max_new_frames),
            "--greedy-prefix-frames",
            str(args.greedy_prefix_frames),
            "--output",
            str(request_path),
        ]
        if args.assistant_random_u is not None:
            command.extend(["--assistant-random-u", str(args.assistant_random_u)])
        subprocess.run(command, check=True)
        token_count = len(tokenizer.encode(chunk, out_type=int))
        request_paths.append(request_path)
        records.append(
            {
                "index": index,
                "text": chunk,
                "text_tokens": token_count,
                "seed": chunk_seed,
                "request": str(request_path),
            }
        )

    output_list = args.output_list.expanduser().resolve()
    output_list.parent.mkdir(parents=True, exist_ok=True)
    output_list.write_text(
        "".join(f"{path}\n" for path in request_paths), encoding="utf-8"
    )
    output_manifest = (
        args.output_manifest.expanduser().resolve()
        if args.output_manifest is not None
        else output_list.with_suffix(".json")
    )
    output_manifest.write_text(
        json.dumps(
            {
                "format_version": 1,
                "input_text": raw_text,
                "chunk_max_tokens": int(args.chunk_max_tokens),
                "assistant_random_u": args.assistant_random_u,
                "chunks": records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote request list: {output_list}")
    for record in records:
        print(
            f"  chunk[{record['index']}] tokens={record['text_tokens']} "
            f"seed={record['seed']} text={record['text']!r}"
        )


if __name__ == "__main__":
    main()
