#!/usr/bin/env python3
"""Run the complete PTQ-ONNX TTS path locally and write a board A/B bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

import full_chain_compare as common


DEFAULT_WORK_DIR = common.DEFAULT_WORK_DIR


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_default_output_dir(work_dir: Path) -> Path:
    parent = work_dir / "reports" / "full_chain_reference"
    parent.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = parent / stem
    suffix = 1
    while candidate.exists():
        candidate = parent / f"{stem}_{suffix:02d}"
        suffix += 1
    return candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full PTQ ONNX TTS locally and create a portable AXERA-board reference bundle.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="quant_v2_u16 directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="new reference bundle directory")
    parser.add_argument("--text", default=common.DEFAULT_TEXT)
    parser.add_argument("--voice", default="Junhao", help="embedded voice if no --prompt-audio-path is set")
    parser.add_argument("--prompt-audio-path", default=None, help="optional voice-clone wav; codec_encode runs locally only")
    parser.add_argument("--max-new-frames", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--greedy-prefix-frames",
        type=int,
        default=0,
        help="use top-1 audio sampling for the first N frames, then resume seeded sampling",
    )
    parser.add_argument(
        "--assistant-random-u",
        type=float,
        default=None,
        help="fix continue/end sampling; 0.5 selects the more probable decision",
    )
    parser.add_argument("--sample-mode", choices=("fixed", "greedy", "full"), default="fixed")
    parser.add_argument(
        "--local-fixed-onnx",
        type=Path,
        default=None,
        help=(
            "optional local-fixed ONNX override; use the original four-input export "
            "to validate audio_random_u sampling before quantization"
        ),
    )
    parser.add_argument("--voice-clone-max-text-tokens", type=int, default=75)
    parser.add_argument("--threads", type=int, default=4, help="local ONNX Runtime CPU intra-op threads")
    parser.add_argument("--enable-wetext", action="store_true")
    parser.add_argument("--warmup", action="store_true", help="do not include a local ONNX warm-up in timing")
    parser.add_argument("--min-audio-cosine", type=float, default=0.98, help="threshold passed to the board comparison")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_new_frames <= 0:
        raise ValueError("--max-new-frames must be positive")
    if args.voice_clone_max_text_tokens <= 0:
        raise ValueError("--voice-clone-max-text-tokens must be positive")
    if not 0.0 <= args.min_audio_cosine <= 1.0:
        raise ValueError("--min-audio-cosine must be in [0, 1]")
    if args.assistant_random_u is not None and not 0.0 <= args.assistant_random_u < 1.0:
        raise ValueError("--assistant-random-u must be in [0, 1)")
    work_dir = args.work_dir.expanduser().resolve()
    if not work_dir.is_dir():
        raise FileNotFoundError(f"--work-dir does not exist: {work_dir}")
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else _make_default_output_dir(work_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    full8_base, concat_waveforms, _merge_audio, write_wav, runtime_constants = common._import_project_runtime(work_dir)
    _sample_mode_fixed, normalize_sample_mode = runtime_constants
    sample_mode = normalize_sample_mode(args.sample_mode, raw_do_sample=args.sample_mode != "greedy")
    runtime_class = common.make_runtime_class(full8_base)
    runtime = runtime_class(
        work_dir=work_dir,
        backend="onnx",
        thread_count=args.threads,
        max_new_frames=args.max_new_frames,
        sample_mode=sample_mode,
        needs_codec_encode=bool(args.prompt_audio_path),
        onnx_model_overrides=(
            {"local_fixed_sampled_frame": args.local_fixed_onnx}
            if args.local_fixed_onnx is not None else None
        ),
    )
    generation_args = SimpleNamespace(
        sample_mode=sample_mode,
        max_new_frames=args.max_new_frames,
        seed=args.seed,
        greedy_prefix_frames=args.greedy_prefix_frames,
        assistant_random_u=args.assistant_random_u,
    )
    common._configure_generation(runtime, generation_args, normalize_sample_mode)
    prepared = runtime.prepare_synthesis_text(
        text=args.text,
        voice=args.voice,
        enable_wetext=bool(args.enable_wetext),
        enable_normalize_tts_text=True,
    )
    prepared_text = str(prepared["text"])
    text_chunks = runtime.split_voice_clone_text(prepared_text, max_tokens=args.voice_clone_max_text_tokens)
    if args.prompt_audio_path:
        encode_begin = time.perf_counter()
        prompt_audio_codes = runtime.encode_reference_audio(args.prompt_audio_path)
        prompt_source: dict[str, Any] = {
            "kind": "onnx_shared_reference_audio",
            "source_path": str(Path(args.prompt_audio_path).expanduser().resolve()),
            "onnx_codec_encode_ms": (time.perf_counter() - encode_begin) * 1000.0,
        }
        # Reference encoding is intentionally not part of the text-to-audio
        # timing on either side of the A/B comparison.
        runtime.timing_collector.clear()
    else:
        prompt_audio_codes = runtime.resolve_prompt_audio_codes(voice=args.voice, prompt_audio_path=None)
        prompt_source = {"kind": "builtin_voice", "voice": args.voice}
    prompt_array = np.asarray(prompt_audio_codes, dtype=np.int32).reshape((-1, common.N_VQ))
    prompt_path = output_dir / "prompt_audio_codes.npy"
    np.save(prompt_path, prompt_array, allow_pickle=False)
    if args.warmup:
        runtime.warmup()
        runtime.timing_collector.clear()
        common._configure_generation(runtime, generation_args, normalize_sample_mode)
    result = common._run_backend(
        runtime,
        prepared_text=prepared_text,
        text_chunks=text_chunks,
        prompt_audio_codes=prompt_audio_codes,
        report_dir=output_dir,
        backend="onnx",
        concat_waveforms=concat_waveforms,
        write_wav=write_wav,
    )
    reference_manifest: dict[str, Any] = {
        "format_version": 1,
        "kind": "moss_tts_onnx_full_chain_reference",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "request": {
            "input_text": args.text,
            "prepared_text": prepared_text,
            "text_chunks": list(text_chunks),
            "voice": args.voice,
            "sample_mode": sample_mode,
            "seed": int(args.seed),
            "greedy_prefix_frames": int(args.greedy_prefix_frames),
            "assistant_random_u": (
                None if args.assistant_random_u is None else float(args.assistant_random_u)
            ),
            "max_new_frames": int(args.max_new_frames),
            "streaming": False,
            "voice_clone_max_text_tokens": int(args.voice_clone_max_text_tokens),
        },
        "prompt": {
            **prompt_source,
            "file": prompt_path.name,
            "sha256": _sha256(prompt_path),
            "shape": list(prompt_array.shape),
        },
        "onnx_reference": {
            "waveform_file": Path(result["waveform_path"]).name,
            "waveform_sha256": _sha256(Path(result["waveform_path"])),
            "audio_tokens_file": Path(result["audio_token_path"]).name,
            "audio_tokens_sha256": _sha256(Path(result["audio_token_path"])),
            "wav_file": Path(result["audio_path"]).name,
            "frame_count": result["frame_count"],
            "audio_samples": result["audio_samples"],
            "sample_rate": result["sample_rate"],
            "channels": result["channels"],
        },
        "comparison_policy": {"min_audio_cosine": float(args.min_audio_cosine)},
        "onnx_run": common._serializable_result(result),
        "source_graphs": {
            "prefill": "ptq_onnx/patched_moss_tts_prefill_finite_mask.onnx",
            "decode": "ptq_onnx/moss_tts_decode_step.onnx",
            "local_fixed_sampled_frame": (
                str(args.local_fixed_onnx.expanduser().resolve())
                if args.local_fixed_onnx is not None
                else "ptq_onnx/moss_tts_local_fixed_sampled_frame.onnx"
            ),
            "codec_decode": "ptq_onnx/moss_audio_tokenizer_decode_full.onnx",
        },
    }
    manifest_path = output_dir / "onnx_reference.json"
    manifest_path.write_text(json.dumps(reference_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del runtime
    print(f"ONNX full-chain reference: {manifest_path}")
    print(f"Copy this whole directory to the board: {output_dir}")
    print(f"frames={result['frame_count']} samples={result['audio_samples']} end_to_end={result['end_to_end_ms']:.2f}ms")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
