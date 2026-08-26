#!/usr/bin/env python3
"""Run complete FP32 static320 ONNX chains and compare generated WAVs/tokens."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from static320_runtime import Static320OnnxTtsRuntime


WORK_DIR = Path(__file__).resolve().parent
TEXTS = (
    ("zh_time", "明天上午九点准时出发。"),
    ("zh_network", "请确认设备已经连接网络。"),
    ("zh_coffee", "散步以后，我们一起喝一杯热咖啡。"),
    ("zh_noise", "请检查这句话结尾是否清晰自然。"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_variant(variant: str) -> dict[str, object]:
    model_dir = WORK_DIR / "onnx" / variant
    output_dir = WORK_DIR / "reports" / "fp32_wav" / variant
    output_dir.mkdir(parents=True, exist_ok=True)
    load_started = time.perf_counter()
    runtime = Static320OnnxTtsRuntime(
        model_dir=model_dir,
        output_dir=output_dir,
        thread_count=4,
        max_new_frames=96,
    )
    load_sec = time.perf_counter() - load_started
    samples: list[dict[str, object]] = []
    for index, (case_id, text) in enumerate(TEXTS):
        wav_path = output_dir / f"{index:03d}_{case_id}.wav"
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
        if frames.size == 0 or waveform.size == 0 or not np.all(np.isfinite(waveform)):
            raise RuntimeError(f"invalid synthesis output for {variant}/{case_id}")
        duration = float(waveform.shape[0]) / float(result["sample_rate"])
        token_path = output_dir / f"{index:03d}_{case_id}.tokens.txt"
        np.savetxt(token_path, frames, fmt="%d")
        sample = {
            "index": index,
            "id": case_id,
            "text": text,
            "frames": int(frames.shape[0]),
            "duration_s": duration,
            "infer_s": infer_sec,
            "rtf": infer_sec / duration,
            "peak": float(np.max(np.abs(waveform))),
            "rms": float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64)))),
            "wav": str(wav_path),
            "wav_sha256": sha256(wav_path),
            "tokens": str(token_path),
            "tokens_sha256": sha256(token_path),
        }
        samples.append(sample)
        print(
            f"[{variant}/{case_id}] frames={sample['frames']} "
            f"duration={duration:.3f}s infer={infer_sec:.3f}s "
            f"rtf={sample['rtf']:.4f}"
        )
    return {
        "variant": variant,
        "model_dir": str(model_dir),
        "model_load_s": load_sec,
        "samples": samples,
    }


def main() -> None:
    full = run_variant("fp32_full")
    newkv = run_variant("fp32_newkv")
    comparisons = []
    all_equal = True
    for full_sample, new_sample in zip(full["samples"], newkv["samples"], strict=True):
        token_equal = full_sample["tokens_sha256"] == new_sample["tokens_sha256"]
        wav_equal = full_sample["wav_sha256"] == new_sample["wav_sha256"]
        all_equal = all_equal and token_equal and wav_equal
        comparisons.append(
            {
                "id": full_sample["id"],
                "tokens_equal": token_equal,
                "wav_equal": wav_equal,
                "frames_full": full_sample["frames"],
                "frames_newkv": new_sample["frames"],
            }
        )
    payload = {
        "full": full,
        "newkv": newkv,
        "comparisons": comparisons,
        "all_equal": all_equal,
    }
    report_path = WORK_DIR / "reports" / "fp32_wav_validation.json"
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"all_equal": all_equal, "report": str(report_path)}, indent=2))
    if not all_equal:
        raise SystemExit("FP32 full-cache and new-row full-chain outputs differ")


if __name__ == "__main__":
    main()
