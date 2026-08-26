#!/usr/bin/env python3
"""Collect real autoregressive static320 decode feeds for ORT calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from static320_runtime import Static320OnnxTtsRuntime


WORK_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = WORK_DIR / "calibration"
TEXTS = (
    ("zh_coffee", "明天上午九点，我们一起去公园散步，然后喝一杯热咖啡。"),
    ("zh_time", "会议安排在明天下午三点二十五分，请提前十分钟到达。"),
    ("zh_list", "请准备一杯温水、两片面包和一个苹果，谢谢。"),
    ("zh_question", "你已经检查过门窗和电源了吗？确认以后我们就出发。"),
    ("mixed_version", "系统版本是V2.3，设备编号为A650，请记录测试结果。"),
    ("en_meeting", "Good morning. The meeting starts at nine thirty."),
    ("zh_rain", "雨停了，风也小了。我们沿着安静的街道慢慢走回家。"),
    ("zh_weekend", "周末我打算整理书架，再去菜市场买菜，晚上和家人一起做饭。"),
)
SELECTED_STEPS = frozenset((0, 4, 12, 24, 40, 64))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        if not args.force:
            raise FileExistsError(f"refusing to overwrite {output_dir}; use --force")
        shutil.rmtree(output_dir)
    feeds_dir = output_dir / "feeds"
    wav_dir = output_dir / "wavs"
    feeds_dir.mkdir(parents=True)
    wav_dir.mkdir(parents=True)

    state: dict[str, object] = {
        "case_id": "",
        "text": "",
        "case_index": -1,
        "decode_step": 0,
    }
    feed_records: list[dict[str, object]] = []

    def record_feed(feed) -> None:
        step = int(state["decode_step"])
        state["decode_step"] = step + 1
        if step not in SELECTED_STEPS:
            return
        feed_index = len(feed_records)
        filename = f"{feed_index:05d}_{state['case_id']}_step{step:03d}.npz"
        path = feeds_dir / filename
        arrays = {
            name: np.ascontiguousarray(np.asarray(value)) for name, value in feed.items()
        }
        np.savez_compressed(path, **arrays)
        feed_records.append(
            {
                "index": feed_index,
                "case_index": int(state["case_index"]),
                "id": str(state["case_id"]),
                "text": str(state["text"]),
                "decode_step": step,
                "past_valid_length": int(arrays["past_valid_lengths"].reshape(-1)[0]),
                "file": str(path.relative_to(output_dir)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
        print(
            f"[feed {feed_index:02d}] id={state['case_id']} step={step} "
            f"past={feed_records[-1]['past_valid_length']} size={path.stat().st_size / 1048576:.1f}MiB"
        )

    load_started = time.perf_counter()
    runtime = Static320OnnxTtsRuntime(
        model_dir=WORK_DIR / "onnx" / "fp32_newkv",
        output_dir=wav_dir,
        thread_count=args.threads,
        max_new_frames=96,
        on_decode_feed=record_feed,
    )
    load_sec = time.perf_counter() - load_started

    samples: list[dict[str, object]] = []
    for index, (case_id, text) in enumerate(TEXTS):
        state.update(
            case_id=case_id,
            text=text,
            case_index=index,
            decode_step=0,
        )
        wav_path = wav_dir / f"{index:03d}_{case_id}.wav"
        started = time.perf_counter()
        result = runtime.synthesize(
            text=text,
            voice="Junhao",
            output_audio_path=wav_path,
            sample_mode="fixed",
            do_sample=True,
            streaming=False,
            max_new_frames=96,
            voice_clone_max_text_tokens=60,
            enable_wetext=False,
            enable_normalize_tts_text=False,
            seed=1234 + index * 1000003,
        )
        infer_sec = time.perf_counter() - started
        frames = np.asarray(result["audio_token_ids"], dtype=np.int32)
        waveform = np.asarray(result["waveform"], dtype=np.float32)
        duration = float(waveform.shape[0]) / float(result["sample_rate"])
        samples.append(
            {
                "index": index,
                "id": case_id,
                "text": text,
                "frames": int(frames.shape[0]),
                "duration_s": duration,
                "infer_s": infer_sec,
                "rtf": infer_sec / duration,
                "decode_calls": int(state["decode_step"]),
                "wav": str(wav_path.relative_to(output_dir)),
                "wav_sha256": sha256(wav_path),
            }
        )
        print(
            f"[{case_id}] frames={samples[-1]['frames']} "
            f"decode_calls={samples[-1]['decode_calls']} rtf={samples[-1]['rtf']:.4f}"
        )

    if len(feed_records) < 24:
        raise RuntimeError(f"too few calibration feeds: {len(feed_records)}")
    first_feed = np.load(output_dir / feed_records[0]["file"])
    tensor_manifest = {
        name: {"shape": list(first_feed[name].shape), "dtype": str(first_feed[name].dtype)}
        for name in first_feed.files
    }
    first_feed.close()
    payload = {
        "kind": "moss_tts_static320_real_autoregressive_calibration",
        "source_model": str(
            WORK_DIR / "onnx" / "fp32_newkv" / "moss_tts_decode_step.onnx"
        ),
        "kv_len": 320,
        "selected_steps": sorted(SELECTED_STEPS),
        "model_load_s": load_sec,
        "feed_count": len(feed_records),
        "tensor_manifest": tensor_manifest,
        "feeds": feed_records,
        "samples": samples,
        "total_feed_bytes": sum(int(item["bytes"]) for item in feed_records),
    }
    manifest_path = output_dir / "calibration_manifest.json"
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {manifest_path}: feeds={len(feed_records)} "
        f"compressed={payload['total_feed_bytes'] / 1073741824:.2f}GiB"
    )


if __name__ == "__main__":
    main()
