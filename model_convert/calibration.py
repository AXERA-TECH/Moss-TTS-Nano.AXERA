from __future__ import annotations

import argparse
import json
import sys
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "python"))

from onnx_tts_runtime import OnnxTtsRuntime
from axera_tts_runtime_full8 import Full8StaticOnnxTtsRuntime


DEFAULT_TEXTS = [
    "欢迎关注模思智能、上海创智学院与复旦大学自然语言处理实验室。",
    "Hello, this is a calibration sample for MOSS-TTS Nano.",
    "上海创智学院正在推进语音合成与边缘部署。",
]


@dataclass
class RecordedFeed:
    model_key: str
    feed_index: int
    input_name: str
    value: np.ndarray


class RecordingSession:
    def __init__(self, model_key: str, session: Any, collector: list[RecordedFeed]) -> None:
        self.model_key = model_key
        self.session = session
        self.collector = collector
        self.run_count = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.session, name)

    def run(self, output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        feed_index = self.run_count
        self.run_count += 1
        for input_name, value in input_feed.items():
            self.collector.append(
                RecordedFeed(
                    model_key=self.model_key,
                    feed_index=feed_index,
                    input_name=str(input_name),
                    value=np.asarray(value).copy(),
                )
            )
        return self.session.run(output_names, input_feed, *args, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MOSS-TTS-Nano calibration samples.")
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Exported TTS ONNX directory used for calibration sample generation.",
    )
    parser.add_argument(
        "--prompt-audio-path",
        default=str(REPO_ROOT / "assets" / "audio" / "zh_1.wav"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "model_convert" / "calib_data"),
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-new-frames", type=int, default=24)
    parser.add_argument("--voice-clone-max-text-tokens", type=int, default=75)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--sample-mode",
        choices=("fixed", "greedy"),
        default="fixed",
        help="fixed covers the default sampled-frame ONNX path; greedy is deterministic and uses host sampling.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Ask synthesize() to use codec streaming decode. Static runtime may force this off for audio quality.",
    )
    parser.add_argument(
        "--codec-decode-step-from-generated",
        action="store_true",
        help="After synthesis, run codec_decode_step manually from generated audio tokens to record step decode feeds.",
    )
    parser.add_argument(
        "--runtime",
        choices=("auto", "dynamic", "static"),
        default="auto",
        help="Use static runtime for static ONNX directories; auto detects static_shapes metadata.",
    )
    parser.add_argument(
        "--text",
        action="append",
        help="Calibration text. Can be passed multiple times; defaults to a small Chinese/English set.",
    )
    return parser.parse_args()


def _is_static_model_dir(model_dir: Path) -> bool:
    manifest_path = model_dir / "browser_poc_manifest.json"
    if not manifest_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tts_meta = json.loads((manifest_path.parent / manifest["model_files"]["tts_meta"]).resolve().read_text(encoding="utf-8"))
    codec_meta = json.loads((manifest_path.parent / manifest["model_files"]["codec_meta"]).resolve().read_text(encoding="utf-8"))
    return bool(tts_meta.get("static_shapes")) or bool(codec_meta.get("static_shapes"))


def _make_runtime(args: argparse.Namespace, model_dir: Path) -> OnnxTtsRuntime:
    runtime_kind = args.runtime
    if runtime_kind == "auto":
        runtime_kind = "static" if _is_static_model_dir(model_dir) else "dynamic"
    runtime_cls = Full8StaticOnnxTtsRuntime if runtime_kind == "static" else OnnxTtsRuntime
    return runtime_cls(
        model_dir=model_dir,
        output_dir=REPO_ROOT / "generated_audio",
        max_new_frames=args.max_new_frames,
        thread_count=args.cpu_threads,
    )


def _install_recorders(runtime: OnnxTtsRuntime) -> list[RecordedFeed]:
    collector: list[RecordedFeed] = []
    runtime.sessions = {
        model_key: RecordingSession(model_key, session, collector)
        for model_key, session in runtime.sessions.items()
    }
    if hasattr(runtime.codec_streaming_session, "session"):
        runtime.codec_streaming_session.session = runtime.sessions["codec_decode_step"]
    return collector


def _safe_name(input_name: str) -> str:
    return input_name.replace("/", "_").replace("\\", "_").replace(":", "_")


def _write_feed_archives(out_dir: Path, feeds: list[RecordedFeed]) -> dict[str, Any]:
    by_model_input: dict[tuple[str, str], list[RecordedFeed]] = defaultdict(list)
    for feed in feeds:
        by_model_input[(feed.model_key, feed.input_name)].append(feed)

    archives: dict[str, Any] = {}
    for (model_key, input_name), records in sorted(by_model_input.items()):
        input_dir = out_dir / model_key / _safe_name(input_name)
        input_dir.mkdir(parents=True, exist_ok=True)
        tar_path = out_dir / model_key / f"{_safe_name(input_name)}.tar.gz"
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        entries = []
        with tarfile.open(tar_path, "w:gz") as tar:
            for sample_index, record in enumerate(records):
                npy_path = input_dir / f"{sample_index:05d}.npy"
                np.save(npy_path, record.value)
                tar.add(npy_path, arcname=f"{_safe_name(input_name)}/{npy_path.name}")
                entries.append(
                    {
                        "file": str(npy_path.relative_to(out_dir)),
                        "feed_index": int(record.feed_index),
                        "shape": list(record.value.shape),
                        "dtype": str(record.value.dtype),
                    }
                )
        archives.setdefault(model_key, {})[input_name] = {
            "tar": str(tar_path.relative_to(out_dir)),
            "count": len(records),
            "entries": entries,
        }
    return archives


def _frames_from_audio_token_ids(audio_token_ids: Any) -> list[list[int]]:
    tokens = np.asarray(audio_token_ids)
    if tokens.size == 0:
        return []
    if tokens.ndim == 3 and tokens.shape[0] == 1:
        tokens = tokens[0]
    if tokens.ndim != 2:
        raise ValueError(f"Expected audio_token_ids shape (frames, channels) or (1, frames, channels), got {tokens.shape}")
    return [[int(item) for item in row] for row in tokens.tolist()]


def _fallback_codec_frames(runtime: OnnxTtsRuntime) -> list[list[int]]:
    n_vq = int(runtime.manifest["tts_config"]["n_vq"])
    static_code_len = int(runtime.codec_meta.get("static_shapes", {}).get("decode_step_code_length", 1) or 1)
    return [[0] * n_vq for _ in range(max(1, static_code_len))]


def _merge_archives(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    merged = dict(previous)
    for model_key, inputs in current.items():
        model_archives = dict(merged.get(model_key, {}))
        model_archives.update(inputs)
        merged[model_key] = model_archives
    return merged


def _record_auxiliary_tts_paths(
    runtime: OnnxTtsRuntime,
    recorded_feeds: list[RecordedFeed],
    start_index: int,
    audio_token_ids: Any,
) -> None:
    """Record PTQ feeds for TTS subgraphs that are bypassed by fixed-frame inference."""
    recent_global_hidden = [
        feed.value
        for feed in recorded_feeds[start_index:]
        if feed.model_key == "local_fixed_sampled_frame" and feed.input_name == "global_hidden"
    ]
    if not recent_global_hidden:
        return

    frames = _frames_from_audio_token_ids(audio_token_ids)
    n_vq = int(runtime.manifest["tts_config"]["n_vq"])
    assistant_slot = int(runtime.manifest["tts_config"]["audio_assistant_slot_token_id"])

    if "local_decoder" in runtime.sessions:
        for sample_index, global_hidden in enumerate(recent_global_hidden[:6]):
            frame = frames[sample_index % len(frames)] if frames else [0] * n_vq
            runtime.run_local_decoder(global_hidden, 0, [])
            for prefix_len in range(min(n_vq, len(frame))):
                runtime.run_local_decoder(global_hidden, assistant_slot, frame[:prefix_len])

    if "local_cached_step" in runtime.sessions:
        local_kv_len = 24
        try:
            local_kv_len = int(runtime.sessions["local_cached_step"].get_inputs()[6].shape[1])
        except (AttributeError, IndexError, TypeError):
            pass
        local_heads = int(runtime.tts_meta["model_config"].get("local_heads", 12))
        local_head_dim = int(runtime.tts_meta["model_config"].get("local_head_dim", 64))
        zero_past = {
            "local_past_key_0": np.zeros((1, local_kv_len, local_heads, local_head_dim), dtype=np.float32),
            "local_past_value_0": np.zeros((1, local_kv_len, local_heads, local_head_dim), dtype=np.float32),
        }
        for sample_index, global_hidden in enumerate(recent_global_hidden[:6]):
            frame = frames[sample_index % len(frames)] if frames else [0] * n_vq
            first_token = int(frame[0]) if frame else 0
            runtime.run_local_cached_step(
                global_hidden,
                text_token_id=0,
                audio_token_id=0,
                channel_index=0,
                step_type=0,
                past_valid_lengths=0,
                local_past_by_name=zero_past,
            )
            runtime.run_local_cached_step(
                global_hidden,
                text_token_id=assistant_slot,
                audio_token_id=0,
                channel_index=0,
                step_type=1,
                past_valid_lengths=1,
                local_past_by_name=zero_past,
            )
            runtime.run_local_cached_step(
                global_hidden,
                text_token_id=0,
                audio_token_id=first_token,
                channel_index=0,
                step_type=2,
                past_valid_lengths=2,
                local_past_by_name=zero_past,
            )


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime = _make_runtime(args, model_dir)
    recorded_feeds = _install_recorders(runtime)
    texts = args.text if args.text else DEFAULT_TEXTS

    samples: list[dict[str, object]] = []
    for index, text in enumerate(texts):
        before_feed_count = len(recorded_feeds)
        result = runtime.synthesize(
            text=text,
            prompt_audio_path=args.prompt_audio_path,
            seed=args.seed + index,
            voice_clone_max_text_tokens=args.voice_clone_max_text_tokens,
            streaming=bool(args.streaming),
            do_sample=args.sample_mode == "fixed",
            sample_mode=args.sample_mode,
            max_new_frames=args.max_new_frames,
            enable_wetext=True,
            enable_normalize_tts_text=True,
        )
        if args.codec_decode_step_from_generated:
            codec_frames = _frames_from_audio_token_ids(result["audio_token_ids"])
            if not codec_frames:
                codec_frames = _fallback_codec_frames(runtime)
            runtime.codec_streaming_session.reset()
            runtime.codec_streaming_session.run_frames(codec_frames)
            runtime.codec_streaming_session.reset()
        _record_auxiliary_tts_paths(runtime, recorded_feeds, before_feed_count, result["audio_token_ids"])
        sample = {
            "index": index,
            "text": text,
            "text_chunks": result["text_chunks"],
            "audio_token_shape": list(result["audio_token_ids"].shape),
            "sample_rate": int(result["sample_rate"]),
            "waveform_shape": list(result["waveform"].shape),
            "audio_path": result["audio_path"],
            "recorded_feed_count": len(recorded_feeds) - before_feed_count,
        }
        samples.append(sample)

    archives = _write_feed_archives(out_dir, recorded_feeds)
    manifest_path = out_dir / "calibration_manifest.json"
    previous_payload = {}
    if manifest_path.exists():
        previous_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        archives = _merge_archives(dict(previous_payload.get("archives", {})), archives)
    payload = {
        "model_dir": str(model_dir),
        "prompt_audio_path": str(Path(args.prompt_audio_path).expanduser().resolve()),
        "seed": int(args.seed),
        "max_new_frames": int(args.max_new_frames),
        "sample_mode": str(args.sample_mode),
        "streaming": bool(args.streaming),
        "codec_decode_step_from_generated": bool(args.codec_decode_step_from_generated),
        "voice_clone_max_text_tokens": int(args.voice_clone_max_text_tokens),
        "feed_count": len(recorded_feeds),
        "samples": list(previous_payload.get("samples", [])) + samples,
        "archives": archives,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Calibration data written to {out_dir}")
    print(f"Calibration manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
