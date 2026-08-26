#!/usr/bin/env python3
"""Create a small ONNX golden trace for localizing autoregressive divergence.

The trace is deliberately reference-driven: every decode input contains the
ONNX KV state, rather than a previous axmodel output.  A board can therefore
test prefill, decode, and fixed-frame sampling independently without running
ONNX, while still using the exact full-chain request that failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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


def _new_trace_dir(work_dir: Path) -> Path:
    parent = work_dir / "reports" / "autoregressive_trace"
    parent.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = parent / stem
    suffix = 1
    while candidate.exists():
        candidate = parent / f"{stem}_{suffix:02d}"
        suffix += 1
    return candidate


def _save_array(trace_dir: Path, relative: Path, array: np.ndarray) -> dict[str, Any]:
    path = trace_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    value = np.ascontiguousarray(np.asarray(array))
    np.save(path, value, allow_pickle=False)
    return {
        "file": str(relative),
        "sha256": _sha256(path),
        "shape": list(value.shape),
        "dtype": str(value.dtype),
    }


def _record_feeds(trace_dir: Path, base: Path, feeds: Mapping[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    return {
        name: _save_array(trace_dir, base / "inputs" / f"{name}.npy", value)
        for name, value in feeds.items()
    }


def _record_expected(trace_dir: Path, base: Path, outputs: Mapping[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    return {
        name: _save_array(trace_dir, base / "expected" / f"{name}.npy", value)
        for name, value in outputs.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate local ONNX prefill/decode/local-fixed golden trace for AXERA board localization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--text", default=common.DEFAULT_TEXT)
    parser.add_argument("--voice", default="Junhao")
    parser.add_argument("--prompt-audio-path", default=None)
    parser.add_argument("--trace-frames", type=int, default=3, help="number of local-fixed decisions to trace")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--greedy-prefix-frames", type=int, default=0)
    parser.add_argument("--assistant-random-u", type=float, default=None)
    parser.add_argument(
        "--local-fixed-onnx",
        type=Path,
        default=None,
        help="optional four-input local-fixed ONNX override",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="record only compact local-fixed feeds while still running ONNX prefill/decode",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--enable-wetext", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.trace_frames <= 0:
        raise ValueError("--trace-frames must be positive")
    if args.greedy_prefix_frames < 0:
        raise ValueError("--greedy-prefix-frames must be non-negative")
    if args.assistant_random_u is not None and not 0.0 <= args.assistant_random_u < 1.0:
        raise ValueError("--assistant-random-u must be in [0, 1)")
    work_dir = args.work_dir.expanduser().resolve()
    if not work_dir.is_dir():
        raise FileNotFoundError(work_dir)
    trace_dir = args.output_dir.expanduser().resolve() if args.output_dir else _new_trace_dir(work_dir)
    trace_dir.mkdir(parents=True, exist_ok=False)

    full8_base, _concat, _merge, _write, runtime_constants = common._import_project_runtime(work_dir)
    _sample_mode_fixed, normalize_sample_mode = runtime_constants
    runtime_class = common.make_runtime_class(full8_base)
    runtime = runtime_class(
        work_dir=work_dir,
        backend="onnx",
        thread_count=args.threads,
        max_new_frames=args.trace_frames,
        sample_mode="fixed",
        needs_codec_encode=bool(args.prompt_audio_path),
        onnx_model_overrides=(
            {"local_fixed_sampled_frame": args.local_fixed_onnx}
            if args.local_fixed_onnx is not None else None
        ),
    )
    generation_args = SimpleNamespace(
        sample_mode="fixed",
        max_new_frames=args.trace_frames,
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
    if args.prompt_audio_path:
        prompt_codes = runtime.encode_reference_audio(args.prompt_audio_path)
        prompt_kind = "onnx_reference_audio"
    else:
        prompt_codes = runtime.resolve_prompt_audio_codes(voice=args.voice, prompt_audio_path=None)
        prompt_kind = "builtin_voice"

    request_rows = runtime.build_voice_clone_request_rows(prompt_codes, runtime.encode_text(prepared_text))
    padded_rows, actual_prefill_length = runtime._pad_request_rows(request_rows)
    prefill_feeds = {
        "input_ids": np.asarray([padded_rows["inputIds"]], dtype=np.int32),
        "attention_mask": np.asarray(padded_rows["attentionMask"], dtype=np.int32),
    }
    prefill_outputs = runtime.sessions["prefill"].run(None, prefill_feeds)
    prefill_names = [item.name for item in runtime.sessions["prefill"].get_outputs()]
    named_prefill = dict(zip(prefill_names, prefill_outputs, strict=True))
    prefill_record = {
        "model_key": "prefill",
        "step": None,
        "inputs": _record_feeds(trace_dir, Path("prefill"), prefill_feeds),
        # The full tensor diagnoses prefill output precision; the final valid
        # position is independently supplied to local_fixed below.
        "expected": _record_expected(trace_dir, Path("prefill"), {"global_hidden": named_prefill["global_hidden"]}),
    }

    global_hidden = np.asarray(named_prefill["global_hidden"], dtype=np.float32)[:, actual_prefill_length - 1, :]
    global_kv_len, _local_kv_len = runtime._infer_kv_lens()
    raw_past = {
        name.replace("present_", "past_"): np.asarray(named_prefill[name])[:, :actual_prefill_length, :, :]
        for name in runtime.tts_meta["onnx"]["prefill_output_names"][1:]
    }
    past_by_name = runtime._pad_kv(raw_past, global_kv_len)
    n_vq = int(runtime.manifest["tts_config"]["n_vq"])
    row_width = n_vq + 1
    records: list[dict[str, Any]] = [] if args.local_only else [prefill_record]
    generated_frames: list[list[int]] = []
    previous_token_sets = [set() for _ in range(n_vq)]

    for step in range(args.trace_frames):
        repetition_mask = np.zeros((1, n_vq, 1024), dtype=np.int32)
        for channel_index, token_set in enumerate(previous_token_sets):
            for token_id in token_set:
                if 0 <= int(token_id) < 1024:
                    repetition_mask[0, channel_index, int(token_id)] = 1
        sampled_assistant_u = min(0.99999994, max(0.0, float(runtime.rng.random())))
        assistant_u = (
            sampled_assistant_u
            if args.assistant_random_u is None else float(args.assistant_random_u)
        )
        assistant_random_u = np.asarray([assistant_u], dtype=np.float32)
        audio_random_u = np.asarray(
            [[float(runtime.rng.random()) for _ in range(n_vq)]], dtype=np.float32
        )
        if step < args.greedy_prefix_frames:
            audio_random_u.fill(0.0)
        local_feeds = {
            "global_hidden": global_hidden.astype(np.float32, copy=False),
            "repetition_seen_mask": repetition_mask,
            "assistant_random_u": assistant_random_u,
        }
        local_input_names = {item.name for item in runtime.sessions["local_fixed_sampled_frame"].get_inputs()}
        if "audio_random_u" in local_input_names:
            local_feeds["audio_random_u"] = audio_random_u
        local_outputs = runtime.sessions["local_fixed_sampled_frame"].run(None, local_feeds)
        local_names = [item.name for item in runtime.sessions["local_fixed_sampled_frame"].get_outputs()]
        named_local = dict(zip(local_names, local_outputs, strict=True))
        records.append(
            {
                "model_key": "local_fixed_sampled_frame",
                "step": step,
                "inputs": _record_feeds(trace_dir, Path("local_fixed") / f"{step:05d}", local_feeds),
                "expected": _record_expected(
                    trace_dir,
                    Path("local_fixed") / f"{step:05d}",
                    {
                        "should_continue": named_local["should_continue"],
                        "frame_token_ids": named_local["frame_token_ids"],
                    },
                ),
            }
        )
        should_continue = bool(int(np.asarray(named_local["should_continue"]).reshape(-1)[0]))
        frame = np.asarray(named_local["frame_token_ids"], dtype=np.int32).reshape(-1).tolist()
        if not should_continue:
            break
        frame = [int(value) for value in frame]
        generated_frames.append(frame)
        for channel_index, token_id in enumerate(frame):
            previous_token_sets[channel_index].add(token_id)
        # The final sampled frame has no following decoder invocation.  This
        # keeps a 3-frame trace to prefill + two full decode/KV reference feeds.
        if step + 1 >= args.trace_frames:
            break
        next_row = np.full((1, 1, row_width), int(runtime.manifest["tts_config"]["audio_pad_token_id"]), dtype=np.int32)
        next_row[0, 0, 0] = int(runtime.manifest["tts_config"]["audio_assistant_slot_token_id"])
        next_row[0, 0, 1:] = np.asarray(frame, dtype=np.int32)
        decode_feeds: dict[str, np.ndarray] = {
            "input_ids": next_row,
            "past_valid_lengths": np.asarray([actual_prefill_length + step], dtype=np.int32),
            **past_by_name,
        }
        decode_outputs = runtime.sessions["decode"].run(None, decode_feeds)
        decode_names = [item.name for item in runtime.sessions["decode"].get_outputs()]
        named_decode = dict(zip(decode_names, decode_outputs, strict=True))
        if not args.local_only:
            records.append(
                {
                    "model_key": "decode",
                    "step": step,
                    "inputs": _record_feeds(trace_dir, Path("decode") / f"{step:05d}", decode_feeds),
                    # global_hidden is the only decoder output consumed by the
                    # immediately following discrete sampler.  KVs are preserved
                    # in the next ONNX-reference decode input, avoiding >100 MiB
                    # of redundant expected-output files.
                    "expected": _record_expected(
                        trace_dir, Path("decode") / f"{step:05d}", {"global_hidden": named_decode["global_hidden"]}
                    ),
                }
            )
        global_hidden = np.asarray(named_decode["global_hidden"], dtype=np.float32)[:, -1, :]
        new_past = {
            name.replace("present_", "past_"): np.asarray(named_decode[name])
            for name in runtime.tts_meta["onnx"]["decode_output_names"][1:]
        }
        new_position = actual_prefill_length + step
        new_padded: dict[str, np.ndarray] = {}
        for name, value in new_past.items():
            buffer = np.zeros((1, global_kv_len, 12, 64), dtype=np.float32)
            if new_position < global_kv_len:
                buffer[:, :new_position, :, :] = value[:, :new_position, :, :]
                buffer[:, new_position, :, :] = value[:, global_kv_len, :, :]
            else:
                buffer[:, : global_kv_len - 1, :, :] = value[:, 1:global_kv_len, :, :]
                buffer[:, global_kv_len - 1, :, :] = value[:, global_kv_len, :, :]
            new_padded[name] = buffer
        past_by_name = new_padded

    manifest = {
        "format_version": 1,
        "kind": "moss_tts_autoregressive_onnx_golden_trace",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "request": {
            "text": args.text,
            "prepared_text": prepared_text,
            "voice": args.voice,
            "prompt_kind": prompt_kind,
            "seed": int(args.seed),
            "greedy_prefix_frames": int(args.greedy_prefix_frames),
            "assistant_random_u": (
                None if args.assistant_random_u is None else float(args.assistant_random_u)
            ),
            "actual_prefill_length": int(actual_prefill_length),
            "trace_frames_requested": int(args.trace_frames),
            "trace_frames_generated": len(generated_frames),
        },
        "source_models": {
            "prefill": "ptq_onnx/patched_moss_tts_prefill_finite_mask.onnx",
            "decode": "ptq_onnx/moss_tts_decode_step.onnx",
            "local_fixed_sampled_frame": (
                str(args.local_fixed_onnx.expanduser().resolve())
                if args.local_fixed_onnx is not None
                else "ptq_onnx/moss_tts_local_fixed_sampled_frame.onnx"
            ),
        },
        "axmodels": {
            "prefill": "axmodels/tts_prefill.axmodel",
            "decode": "axmodels/tts_decode_step.axmodel",
            "local_fixed_sampled_frame": "axmodels/tts_local_fixed_sampled_frame.axmodel",
        },
        "records": records,
        "onnx_generated_frames": generated_frames,
    }
    manifest_path = trace_dir / "trace_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Golden trace: {manifest_path}")
    print(f"records={len(records)} traced_frames={len(generated_frames)} actual_prefill_length={actual_prefill_length}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
