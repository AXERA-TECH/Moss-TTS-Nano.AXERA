#!/usr/bin/env python3
"""Run only axmodels on an AXERA board against a local ONNX reference bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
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


def _new_result_dir(reference_dir: Path) -> Path:
    stem = datetime.now().strftime("board_axmodel_%Y%m%d_%H%M%S")
    candidate = reference_dir / stem
    suffix = 1
    while candidate.exists():
        candidate = reference_dir / f"{stem}_{suffix:02d}"
        suffix += 1
    return candidate


def _load_reference(reference_dir: Path) -> dict[str, Any]:
    manifest_path = reference_dir / "onnx_reference.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"ONNX reference manifest is missing: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("format_version") != 1 or data.get("kind") != "moss_tts_onnx_full_chain_reference":
        raise ValueError(f"Unsupported reference bundle: {manifest_path}")
    return data


def _load_checked_array(reference_dir: Path, file_name: str, expected_sha256: str, label: str) -> np.ndarray:
    path = reference_dir / file_name
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    actual_hash = _sha256(path)
    if actual_hash != expected_sha256:
        raise RuntimeError(f"{label} SHA-256 mismatch: expected {expected_sha256}, got {actual_hash}")
    return np.load(path, allow_pickle=False)


def _token_generation_diagnostics(tokens: np.ndarray, max_new_frames: int) -> dict[str, Any]:
    """Summarize natural stopping and exact periodic token loops.

    A sampled axmodel is not expected to reproduce every ONNX token exactly:
    small logit perturbations can cross a sampling CDF boundary.  Reaching the
    frame cap or entering a repeated multi-frame cycle is a much stronger
    signal for the audible phrase-repetition failure we are diagnosing.
    """
    frames = np.asarray(tokens, dtype=np.int32).reshape((-1, common.N_VQ))
    frame_count = int(len(frames))
    unique_frame_count = int(len(np.unique(frames, axis=0))) if frame_count else 0
    best: dict[str, int] | None = None
    max_period = min(16, frame_count // 2)
    for period in range(1, max_period + 1):
        for start in range(0, frame_count - 2 * period + 1):
            repeats = 1
            while start + (repeats + 1) * period <= frame_count:
                left = frames[start : start + period]
                right = frames[start + repeats * period : start + (repeats + 1) * period]
                if not np.array_equal(left, right):
                    break
                repeats += 1
            if repeats < 2:
                continue
            candidate = {
                "start_frame": int(start),
                "period_frames": int(period),
                "repeat_count": int(repeats),
                "span_frames": int(period * repeats),
            }
            score = (candidate["span_frames"], candidate["repeat_count"], -candidate["period_frames"])
            if best is None:
                best = candidate
            else:
                best_score = (best["span_frames"], best["repeat_count"], -best["period_frames"])
                if score > best_score:
                    best = candidate
    suspicious = bool(best and best["repeat_count"] >= 3 and best["span_frames"] >= 6)
    duplicate_frame_count = int(frame_count - unique_frame_count)
    duplicate_frame_ratio = (
        float(duplicate_frame_count / frame_count) if frame_count else 0.0
    )
    reached_frame_cap = bool(frame_count >= int(max_new_frames))
    repetition_warning = bool(
        suspicious or (reached_frame_cap and duplicate_frame_ratio >= 0.10)
    )
    return {
        "frame_count": frame_count,
        "max_new_frames": int(max_new_frames),
        "stopped_before_frame_cap": bool(frame_count < int(max_new_frames)),
        "reached_frame_cap": reached_frame_cap,
        "unique_frame_count": unique_frame_count,
        "duplicate_frame_count": duplicate_frame_count,
        "duplicate_frame_ratio": duplicate_frame_ratio,
        "longest_exact_cycle": best,
        "suspicious_exact_cycle": suspicious,
        "repetition_warning": repetition_warning,
        "generation_warning": bool(reached_frame_cap or repetition_warning),
    }


def _print_generation_diagnostics(name: str, diagnostics: Mapping[str, Any]) -> None:
    cycle = diagnostics["longest_exact_cycle"]
    cycle_text = "none" if cycle is None else (
        f"start={cycle['start_frame']},period={cycle['period_frames']},"
        f"repeats={cycle['repeat_count']},span={cycle['span_frames']}"
    )
    print(
        f"[GEN:{name}] stopped_before_cap={diagnostics['stopped_before_frame_cap']} "
        f"unique={diagnostics['unique_frame_count']}/{diagnostics['frame_count']} "
        f"repetition_warning={diagnostics['repetition_warning']} "
        f"generation_warning={diagnostics['generation_warning']} cycle={cycle_text}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run axmodels only on an AXERA board and compare with a local ONNX full-chain reference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="board quant_v2_u16 directory")
    parser.add_argument("--reference-dir", type=Path, required=True, help="copied host reference-bundle directory")
    parser.add_argument(
        "--axmodel-dir",
        type=Path,
        default=None,
        help=(
            "optional candidate directory. Each axmodel found here overrides the matching "
            "model in <work-dir>/axmodels; missing models use the accepted defaults"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="default: <reference-dir>/board_axmodel_<timestamp>")
    parser.add_argument("--threads", type=int, default=4, help="required by shared runtime setup; NPU inference is unaffected")
    parser.add_argument("--warmup", action="store_true", help="warm up axmodels before measured inference")
    parser.add_argument("--min-audio-cosine", type=float, default=None, help="default: threshold embedded in the reference bundle")
    parser.add_argument("--strict", action="store_true", help="return non-zero when the audio cosine is below threshold")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    work_dir = args.work_dir.expanduser().resolve()
    reference_dir = args.reference_dir.expanduser().resolve()
    candidate_axmodel_dir = args.axmodel_dir.expanduser().resolve() if args.axmodel_dir else None
    if not work_dir.is_dir():
        raise FileNotFoundError(f"--work-dir does not exist: {work_dir}")
    if candidate_axmodel_dir is not None and not candidate_axmodel_dir.is_dir():
        raise FileNotFoundError(f"--axmodel-dir does not exist: {candidate_axmodel_dir}")
    reference = _load_reference(reference_dir)
    request = reference["request"]
    prompt_info = reference["prompt"]
    onnx_info = reference["onnx_reference"]
    prompt_array = _load_checked_array(reference_dir, prompt_info["file"], prompt_info["sha256"], "prompt_audio_codes")
    onnx_waveform = _load_checked_array(
        reference_dir, onnx_info["waveform_file"], onnx_info["waveform_sha256"], "onnx waveform"
    )
    onnx_tokens = _load_checked_array(
        reference_dir, onnx_info["audio_tokens_file"], onnx_info["audio_tokens_sha256"], "onnx audio tokens"
    )
    prompt_array = np.asarray(prompt_array, dtype=np.int32).reshape((-1, common.N_VQ))
    onnx_tokens = np.asarray(onnx_tokens, dtype=np.int32).reshape((-1, common.N_VQ))
    if not prompt_array.size:
        raise ValueError("Reference bundle has no prompt audio codes")
    if bool(request.get("streaming", True)):
        raise ValueError("Only non-streaming full codec decode reference bundles are supported")
    min_audio_cosine = (
        float(args.min_audio_cosine)
        if args.min_audio_cosine is not None
        else float(reference["comparison_policy"]["min_audio_cosine"])
    )
    if not 0.0 <= min_audio_cosine <= 1.0:
        raise ValueError("--min-audio-cosine must be in [0, 1]")
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else _new_result_dir(reference_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    full8_base, concat_waveforms, _merge_audio, write_wav, runtime_constants = common._import_project_runtime(work_dir)
    _sample_mode_fixed, normalize_sample_mode = runtime_constants
    sample_mode = normalize_sample_mode(str(request["sample_mode"]), raw_do_sample=str(request["sample_mode"]) != "greedy")
    runtime_class = common.make_runtime_class(full8_base)
    runtime = runtime_class(
        work_dir=work_dir,
        backend="axmodel",
        thread_count=args.threads,
        max_new_frames=int(request["max_new_frames"]),
        sample_mode=sample_mode,
        # Prompt codes were already generated locally and are read above.
        needs_codec_encode=False,
        candidate_axmodel_dir=candidate_axmodel_dir,
    )
    generation_args = SimpleNamespace(
        sample_mode=sample_mode,
        max_new_frames=int(request["max_new_frames"]),
        seed=int(request["seed"]),
        greedy_prefix_frames=int(request.get("greedy_prefix_frames", 0)),
    )
    common._configure_generation(runtime, generation_args, normalize_sample_mode)
    if args.warmup:
        runtime.warmup()
        runtime.timing_collector.clear()
        common._configure_generation(runtime, generation_args, normalize_sample_mode)
    axmodel_result = common._run_backend(
        runtime,
        prepared_text=str(request["prepared_text"]),
        text_chunks=[str(value) for value in request["text_chunks"]],
        prompt_audio_codes=prompt_array.tolist(),
        report_dir=output_dir,
        backend="axmodel",
        concat_waveforms=concat_waveforms,
        write_wav=write_wav,
    )
    audio = common._compare_audio(onnx_waveform, axmodel_result["_waveform"])
    cosine = audio["cosine_common"]
    audio_passed = cosine is not None and float(cosine) >= min_audio_cosine
    onnx_run = dict(reference["onnx_run"])
    generation_diagnostics = {
        "onnx": _token_generation_diagnostics(onnx_tokens, int(request["max_new_frames"])),
        "axmodel": _token_generation_diagnostics(
            axmodel_result["_tokens"], int(request["max_new_frames"])
        ),
    }
    report = {
        "format_version": 1,
        "kind": "moss_tts_board_axmodel_against_local_onnx_reference",
        "reference_dir": str(reference_dir),
        "reference_manifest": "onnx_reference.json",
        "reference_created_at_utc": reference.get("created_at_utc"),
        "configuration": {
            **request,
            "warmup": bool(args.warmup),
            "board_runtime_threads": int(args.threads),
            "candidate_axmodel_dir": str(candidate_axmodel_dir) if candidate_axmodel_dir else None,
        },
        "reference_audio": prompt_info,
        "backends": {
            "onnx": onnx_run,
            "axmodel": common._serializable_result(axmodel_result),
        },
        "comparison": {
            "audio_tokens": common._compare_tokens(onnx_tokens, axmodel_result["_tokens"]),
            "audio": audio,
            "onnx_end_to_end_ms": onnx_run["end_to_end_ms"],
            "axmodel_end_to_end_ms": axmodel_result["end_to_end_ms"],
            "speedup": (
                float(onnx_run["end_to_end_ms"]) / float(axmodel_result["end_to_end_ms"])
                if float(axmodel_result["end_to_end_ms"]) > 0
                else None
            ),
            "min_audio_cosine": min_audio_cosine,
            "audio_passed_threshold": audio_passed,
        },
        "generation_diagnostics": generation_diagnostics,
        "models_not_executed_by_this_mode": common._unexecuted_models(
            sample_mode,
            None if prompt_info.get("kind") == "builtin_voice" else "shared_onnx_prompt_codes",
        ),
    }
    report_path = output_dir / "full_chain_compare.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    common._print_summary(report)
    _print_generation_diagnostics("ONNX", generation_diagnostics["onnx"])
    _print_generation_diagnostics("AXMODEL", generation_diagnostics["axmodel"])
    print(f"Report JSON: {report_path}")
    print(f"axmodel wav: {axmodel_result['audio_path']}")
    print(f"axmodel tokens: {axmodel_result['audio_token_path']}")
    if args.strict and not audio_passed:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
