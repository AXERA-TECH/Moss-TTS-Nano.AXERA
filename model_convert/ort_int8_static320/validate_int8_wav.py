#!/usr/bin/env python3
"""Generate FP32/INT8 static320 WAV suites and summarize autoregressive drift."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from static320_runtime import Static320OnnxTtsRuntime


WORK_DIR = Path(__file__).resolve().parent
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
VARIANTS = ("fp32_newkv", "int8_qdq", "int8_qoperator")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def waveform_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    count = min(reference.shape[0], candidate.shape[0])
    x = np.asarray(reference[:count], dtype=np.float64).reshape(-1)
    y = np.asarray(candidate[:count], dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    cosine = float(np.dot(x, y) / denominator) if denominator else float(np.array_equal(x, y))
    return {
        "aligned_samples": count,
        "cosine": cosine,
        "mse": float(np.mean(np.square(x - y))),
    }


def token_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, object]:
    common_frames = min(reference.shape[0], candidate.shape[0])
    ref_common = reference[:common_frames]
    cand_common = candidate[:common_frames]
    equal = ref_common == cand_common
    frame_equal = np.all(equal, axis=1)
    prefix = 0
    for value in frame_equal:
        if not bool(value):
            break
        prefix += 1
    return {
        "reference_frames": int(reference.shape[0]),
        "candidate_frames": int(candidate.shape[0]),
        "frame_delta": int(candidate.shape[0] - reference.shape[0]),
        "common_frames": common_frames,
        "identical_prefix_frames": prefix,
        "equal_frame_ratio": float(np.mean(frame_equal)) if common_frames else 0.0,
        "equal_token_ratio": float(np.mean(equal)) if common_frames else 0.0,
        "all_equal": bool(np.array_equal(reference, candidate)),
    }


def run_variant(variant: str) -> dict[str, object]:
    model_dir = WORK_DIR / "onnx" / variant
    output_dir = WORK_DIR / "reports" / "int8_wav" / variant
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
        token_path = output_dir / f"{index:03d}_{case_id}.tokens.npy"
        np.save(token_path, frames, allow_pickle=False)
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
        }
        samples.append(sample)
        print(
            f"[{variant}/{case_id}] frames={sample['frames']} "
            f"duration={duration:.3f}s rtf={sample['rtf']:.4f}"
        )
    return {
        "variant": variant,
        "model_dir": str(model_dir),
        "model_load_s": load_sec,
        "samples": samples,
    }


def main() -> None:
    variants = {variant: run_variant(variant) for variant in VARIANTS}
    comparisons: dict[str, list[dict[str, object]]] = {}
    fp32_samples = variants["fp32_newkv"]["samples"]
    for candidate_name in ("int8_qdq", "int8_qoperator"):
        candidate_comparisons = []
        for reference, candidate in zip(
            fp32_samples, variants[candidate_name]["samples"], strict=True
        ):
            reference_tokens = np.load(reference["tokens"], allow_pickle=False)
            candidate_tokens = np.load(candidate["tokens"], allow_pickle=False)
            import soundfile as sf

            reference_waveform, reference_rate = sf.read(reference["wav"], dtype="float32")
            candidate_waveform, candidate_rate = sf.read(candidate["wav"], dtype="float32")
            if reference_rate != candidate_rate:
                raise ValueError("sample-rate mismatch")
            candidate_comparisons.append(
                {
                    "id": reference["id"],
                    "tokens": token_metrics(reference_tokens, candidate_tokens),
                    "waveform": waveform_metrics(reference_waveform, candidate_waveform),
                }
            )
        comparisons[candidate_name] = candidate_comparisons

    payload = {"variants": variants, "comparisons": comparisons}
    report_path = WORK_DIR / "reports" / "int8_wav_validation.json"
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for candidate_name, items in comparisons.items():
        print(f"\n{candidate_name} versus fp32_newkv")
        for item in items:
            token = item["tokens"]
            print(
                f"  {item['id']}: frames={token['candidate_frames']} "
                f"delta={token['frame_delta']:+d} prefix={token['identical_prefix_frames']} "
                f"token_equal={token['equal_token_ratio']:.3f}"
            )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
