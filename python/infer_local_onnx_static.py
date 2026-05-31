"""
MOSS-TTS-Nano static ONNX inference.

Pipeline:
  prefill(static 512) -> decode_step(static KV-cache) -> local_decoder -> codec_decode
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = _HERE.parent
_MOSS_TTS_NANO_DIR = _PKG_ROOT

if str(_MOSS_TTS_NANO_DIR) not in sys.path:
    sys.path.insert(0, str(_MOSS_TTS_NANO_DIR))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from axera_tts_runtime_full8 import Full8StaticOnnxTtsRuntime  # noqa: E402


DEFAULT_MODEL_DIR = str(_PKG_ROOT / "configs")
DEFAULT_OUTPUT_DIR = _PKG_ROOT / "outputs"
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class LocalDecoderCodecDecodeRuntime(Full8StaticOnnxTtsRuntime):
    """Force the host-sampled local_decoder path used by the reference script."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        removed = self.sessions.pop("local_fixed_sampled_frame", None)
        if removed is not None:
            logging.info("disabled local_fixed_sampled_frame; forcing local_decoder chain")


def set_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MOSS-TTS-Nano static ONNX inference "
        "(prefill -> decode_step -> local_decoder -> codec_decode)"
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Static ONNX model config directory")
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument("--voice", default="Junhao", help="Voice preset name")
    parser.add_argument(
        "--prompt-audio-path",
        "--reference-audio-path",
        dest="prompt_audio_path",
        default=None,
        help="Reference audio path; overrides --voice when provided",
    )
    parser.add_argument("--output-audio-path", default=None, help="Output WAV path")
    parser.add_argument("--cpu-threads", type=int, default=4, help="ONNX Runtime intra-op thread count")
    parser.add_argument("--execution-provider", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-new-frames", type=int, default=300, help="Maximum generated audio frames")
    parser.add_argument("--do-sample", type=int, choices=[0, 1], default=1)
    parser.add_argument("--sample-mode", choices=("greedy", "fixed", "full"), default="full")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--voice-clone-max-text-tokens", type=int, default=75)
    parser.add_argument("--disable-wetext-processing", action="store_true")
    parser.add_argument("--disable-normalize-tts-text", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> dict:
    set_logging()
    args = parse_args(argv)

    t0 = time.perf_counter()

    logging.info("loading static ONNX model config: %s", args.model_dir)
    runtime = LocalDecoderCodecDecodeRuntime(
        model_dir=args.model_dir,
        thread_count=args.cpu_threads,
        max_new_frames=args.max_new_frames,
        do_sample=bool(args.do_sample),
        sample_mode=args.sample_mode,
        execution_provider=args.execution_provider,
    )

    enable_wetext = not bool(args.disable_wetext_processing)
    enable_normalize_tts_text = not bool(args.disable_normalize_tts_text)

    prepared = runtime.prepare_synthesis_text(
        text=args.text,
        voice=args.voice or "",
        enable_wetext=enable_wetext,
        enable_normalize_tts_text=enable_normalize_tts_text,
    )
    prepared_text = str(prepared["text"])
    logging.info(
        "text normalization method=%s language=%s text_chars=%d",
        prepared["normalization_method"],
        prepared.get("text_normalization_language", "n/a"),
        len(prepared_text),
    )

    if args.output_audio_path:
        output_path = args.output_audio_path
    else:
        text_slug = args.text[:20].replace(" ", "_").replace("/", "_")
        output_path = str(DEFAULT_OUTPUT_DIR / f"onnx_static_{text_slug}.wav")

    result = runtime.synthesize(
        text=args.text,
        voice=args.voice,
        prompt_audio_path=args.prompt_audio_path,
        output_audio_path=output_path,
        sample_mode=args.sample_mode,
        do_sample=bool(args.do_sample),
        streaming=False,
        max_new_frames=args.max_new_frames,
        voice_clone_max_text_tokens=args.voice_clone_max_text_tokens,
        enable_wetext=enable_wetext,
        enable_normalize_tts_text=enable_normalize_tts_text,
        seed=args.seed,
    )

    wall_time = time.perf_counter() - t0
    frames = int(result["audio_token_ids"].shape[0])
    sample_rate = int(result["sample_rate"])
    audio_duration = frames * 0.08
    rtf = wall_time / audio_duration if audio_duration > 0 else float("inf")

    logging.info(
        "static onnx done | path=%s | sample_rate=%d | frames=%d | audio=%.2fs | wall=%.2fs | rtf=%.2f | chunks=%d",
        result.get("audio_path", "?"),
        sample_rate,
        frames,
        audio_duration,
        wall_time,
        rtf,
        len(result.get("chunk_results", [])),
    )
    print(f"\n{'='*60}")
    print(" Static ONNX Inference Result")
    print(f"{'='*60}")
    print(f"  Output:           {result.get('audio_path', '?')}")
    print(f"  Frames:           {frames}")
    print(f"  Audio duration:   {audio_duration:.2f}s")
    print(f"  Wall time:        {wall_time:.2f}s")
    print(f"  RTF:              {rtf:.2f}")
    print(f"  Sample mode:      {args.sample_mode}")
    print("  KV-cache:         static")
    print(f"{'='*60}\n")

    return {"frames": frames, "audio_duration": audio_duration, "wall_time": wall_time, "rtf": rtf}


if __name__ == "__main__":
    main()
