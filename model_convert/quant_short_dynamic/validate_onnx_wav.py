#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


TEXTS = (
    ("zh_time", "明天上午九点准时出发。"),
    ("zh_network", "请确认设备已经连接网络。"),
    ("zh_noise", "请检查句末是否存在噪音。"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    work_dir = Path(__file__).resolve().parent
    convert_root = work_dir.parents[1]
    sys.path.insert(0, str(convert_root))
    sys.path.insert(0, str(convert_root / "python"))
    from axera_tts_runtime_full8 import Full8StaticOnnxTtsRuntime

    class ShortDynamicOnnxTtsRuntime(Full8StaticOnnxTtsRuntime):
        def _infer_kv_lens(self) -> tuple[int, int]:
            return 0, 24

    model_dir = work_dir / "onnxsim" / "tts_short_256"
    output_dir = work_dir / "reports" / "onnxsim_wav"
    output_dir.mkdir(parents=True, exist_ok=True)
    load_t0 = time.perf_counter()
    runtime = ShortDynamicOnnxTtsRuntime(
        model_dir=model_dir,
        output_dir=output_dir,
        thread_count=4,
        max_new_frames=96,
    )
    load_sec = time.perf_counter() - load_t0

    samples: list[dict[str, object]] = []
    for index, (case_id, text) in enumerate(TEXTS):
        wav_path = output_dir / f"{index:03d}_{case_id}.wav"
        infer_t0 = time.perf_counter()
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
        infer_sec = time.perf_counter() - infer_t0
        waveform = np.asarray(result["waveform"], dtype=np.float32)
        frames = np.asarray(result["audio_token_ids"], dtype=np.int32)
        if not np.all(np.isfinite(waveform)) or waveform.size == 0 or frames.size == 0:
            raise RuntimeError(f"invalid ONNX WAV result: {case_id}")
        duration = float(waveform.shape[0]) / float(result["sample_rate"])
        samples.append({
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
        })
        np.savetxt(output_dir / f"{index:03d}_{case_id}.tokens.txt", frames, fmt="%d")
        print(
            f"[{case_id}] frames={samples[-1]['frames']} duration={duration:.3f}s "
            f"infer={infer_sec:.3f}s rtf={samples[-1]['rtf']:.4f} wav={wav_path}"
        )

    payload = {
        "model_dir": str(model_dir),
        "model_load_s": load_sec,
        "samples": samples,
        "all_valid": True,
    }
    report = work_dir / "reports" / "onnxsim_wav_validation.json"
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
