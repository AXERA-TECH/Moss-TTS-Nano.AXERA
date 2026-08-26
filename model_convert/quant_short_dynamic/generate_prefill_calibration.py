#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np
import sentencepiece as spm


DEFAULT_TEXTS = [
    "明天上午九点准时出发。",
    "请把窗户轻轻关好。",
    "今天下午可能会下雨。",
    "会议将在十分钟后开始。",
    "欢迎使用智能语音助手。",
    "请确认设备已经连接网络。",
    "晚饭以后我们一起散步。",
    "这个方案还需要继续验证。",
    "温度保持在二十五摄氏度。",
    "文件已经保存到指定目录。",
    "前方路口请注意减速慢行。",
    "系统将在明天自动更新。",
    "请准备一杯温水和面包。",
    "周末我们打算去公园。",
    "所有测试结果都已记录。",
    "新的模型正在设备上运行。",
    "语音听起来应该自然连贯。",
    "收到消息以后请及时回复。",
    "现在开始进行性能测试。",
    "这句话包含数字二零二六。",
    "Good morning, the meeting starts soon.",
    "Version two point three is ready.",
    "设备编号是A六五零。",
    "请检查句末是否存在噪音。",
]


def build_text_rows(token_ids: list[int], cfg: dict[str, object]) -> list[list[int]]:
    row_width = int(cfg["n_vq"]) + 1
    rows: list[list[int]] = []
    for token_id in token_ids:
        row = [int(cfg["audio_pad_token_id"])] * row_width
        row[0] = int(token_id)
        rows.append(row)
    return rows


def build_audio_rows(codes: list[list[int]], cfg: dict[str, object]) -> list[list[int]]:
    row_width = int(cfg["n_vq"]) + 1
    rows: list[list[int]] = []
    for code_row in codes:
        row = [int(cfg["audio_pad_token_id"])] * row_width
        row[0] = int(cfg["audio_user_slot_token_id"])
        for index, token_id in enumerate(code_row[: int(cfg["n_vq"])]):
            row[index + 1] = int(token_id)
        rows.append(row)
    return rows


def write_archive(root: Path, input_name: str, arrays: list[np.ndarray]) -> dict[str, object]:
    input_dir = root / input_name
    input_dir.mkdir(parents=True, exist_ok=True)
    tar_path = root / f"{input_name}.tar.gz"
    entries: list[dict[str, object]] = []
    with tarfile.open(tar_path, "w:gz") as archive:
        for index, array in enumerate(arrays):
            npy_path = input_dir / f"{index:05d}.npy"
            np.save(npy_path, array)
            archive.add(npy_path, arcname=f"{input_name}/{npy_path.name}")
            entries.append({
                "file": str(npy_path),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            })
    return {"tar": str(tar_path), "count": len(arrays), "entries": entries}


def main() -> None:
    work_dir = Path(__file__).resolve().parent
    default_config = work_dir.parents[2] / "MOSS-TTS-Nano.AXERA.Optimized" / "configs"
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, default=default_config)
    parser.add_argument("--output-dir", type=Path, default=work_dir / "calibration" / "prefill")
    parser.add_argument("--voice", default="Junhao")
    parser.add_argument("--prefill-seq", type=int, default=256)
    parser.add_argument("--text", action="append")
    args = parser.parse_args()

    config_dir = args.config_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((config_dir / "browser_poc_manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["tts_config"]
    templates = manifest["prompt_templates"]
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(config_dir / manifest["model_files"]["tokenizer_model"])
    )
    voice = next((item for item in manifest["builtin_voices"] if item["voice"] == args.voice), None)
    if voice is None:
        raise SystemExit(f"voice not found: {args.voice}")

    input_arrays: list[np.ndarray] = []
    mask_arrays: list[np.ndarray] = []
    samples: list[dict[str, object]] = []
    texts = args.text or DEFAULT_TEXTS
    row_width = int(cfg["n_vq"]) + 1
    for index, text in enumerate(texts):
        token_ids = [int(value) for value in tokenizer.encode(text, out_type=int)]
        prefix_ids = [*templates["user_prompt_prefix_token_ids"], int(cfg["audio_start_token_id"])]
        suffix_ids = [
            int(cfg["audio_end_token_id"]),
            *templates["user_prompt_after_reference_token_ids"],
            *token_ids,
            *templates["assistant_prompt_prefix_token_ids"],
            int(cfg["audio_start_token_id"]),
        ]
        rows = [
            *build_text_rows(prefix_ids, cfg),
            *build_audio_rows(voice["prompt_audio_codes"], cfg),
            *build_text_rows(suffix_ids, cfg),
        ]
        actual_len = len(rows)
        if actual_len > args.prefill_seq:
            raise SystemExit(
                f"calibration text does not fit prefill_seq={args.prefill_seq}: "
                f"actual_len={actual_len}, text={text}"
            )
        pad_row = [int(cfg["audio_pad_token_id"])] * row_width
        pad_row[0] = int(cfg["pad_token_id"])
        padded = rows + [pad_row[:] for _ in range(args.prefill_seq - actual_len)]
        mask = [1] * actual_len + [0] * (args.prefill_seq - actual_len)
        input_arrays.append(np.asarray(padded, dtype=np.int32).reshape(1, args.prefill_seq, row_width))
        mask_arrays.append(np.asarray(mask, dtype=np.int32).reshape(1, args.prefill_seq))
        samples.append({
            "index": index,
            "text": text,
            "text_tokens": len(token_ids),
            "actual_len": actual_len,
        })

    archives = {
        "input_ids": write_archive(output_dir, "input_ids", input_arrays),
        "attention_mask": write_archive(output_dir, "attention_mask", mask_arrays),
    }
    payload = {
        "profile": "short_dynamic_256",
        "voice": args.voice,
        "prefill_seq": args.prefill_seq,
        "sample_count": len(samples),
        "actual_len_min": min(int(item["actual_len"]) for item in samples),
        "actual_len_max": max(int(item["actual_len"]) for item in samples),
        "samples": samples,
        "archives": archives,
    }
    manifest_path = output_dir.parent / "calibration_manifest.json"
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(samples)} prefill calibration samples to {output_dir}; "
        f"actual_len={payload['actual_len_min']}..{payload['actual_len_max']}"
    )


if __name__ == "__main__":
    main()

