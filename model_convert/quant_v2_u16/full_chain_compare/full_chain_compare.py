#!/usr/bin/env python3
"""Board-side end-to-end comparison: PTQ ONNX Runtime versus AXERA axmodel.

The comparison deliberately uses the exact ONNX graphs from which the accepted
axmodels were built.  In particular, it uses the finite-attention-mask prefill
patch and the no-ScatterND streaming-codec patch.  ``codec_encode`` is not an
accepted axmodel in this delivery, so a supplied reference wav is encoded once
with ONNX Runtime and the resulting prompt codes are shared by both backends.

The default is an embedded voice, which bypasses ``codec_encode`` entirely.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = SCRIPT_DIR.parent
DEFAULT_TEXT = "欢迎关注模思智能、上海创智学院与复旦大学自然语言处理实验室。"
N_VQ = 16


def _project_root(work_dir: Path) -> Path:
    # <project>/model_convert/quant_v2_u16
    try:
        return work_dir.resolve().parents[1]
    except IndexError as exc:
        raise ValueError(f"Unexpected --work-dir layout: {work_dir}") from exc


def _import_project_runtime(work_dir: Path) -> tuple[Any, Any, Any, Any, Any]:
    project_root = _project_root(work_dir)
    python_dir = project_root / "python"
    # In the supplied workspace MOSS-TTS-Nano.AXERA and MOSS-TTS-Nano are
    # siblings.  Keep the in-project candidate first for a self-contained
    # board deployment where it has been copied below this project instead.
    source_candidates = (project_root / "MOSS-TTS-Nano", project_root.parent / "MOSS-TTS-Nano")
    source_dir = next((item for item in source_candidates if item.is_dir()), None)
    required_dirs = [python_dir]
    if source_dir is not None:
        required_dirs.append(source_dir)
    for directory in required_dirs:
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Required project runtime directory is missing: {directory}. "
                "Copy python/ and the MOSS-TTS-Nano source project to the board."
            )
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from axera_tts_runtime_full8 import Full8StaticOnnxTtsRuntime
    from onnx_tts_runtime import _concat_waveforms, _merge_audio_channels, _write_waveform_to_wav
    from ort_cpu_runtime import SAMPLE_MODE_FIXED, _normalize_sample_mode

    return Full8StaticOnnxTtsRuntime, _concat_waveforms, _merge_audio_channels, _write_waveform_to_wav, (
        SAMPLE_MODE_FIXED,
        _normalize_sample_mode,
    )


class NamedTensor:
    """Small subset of ONNX Runtime NodeArg used by the existing runtime."""

    def __init__(self, name: str, shape: Sequence[Any] | None = None, dtype: Any = None) -> None:
        self.name = str(name)
        self.shape = list(shape) if shape is not None else []
        self.type = None if dtype is None else str(dtype)


def _tensor_shape(value: Any) -> Sequence[Any] | None:
    if isinstance(value, Mapping):
        return value.get("shape") or value.get("dims")
    return getattr(value, "shape", None) or getattr(value, "dims", None)


class AxmodelSession:
    """Make an axengine session look like an ONNX Runtime session.

    Runtime code names outputs through ``get_outputs``.  The axmodel API may
    omit output metadata on some board versions, therefore expected ONNX names
    are always retained while real input shapes are kept when available.
    """

    def __init__(self, path: Path, input_names: Sequence[str], output_names: Sequence[str]) -> None:
        try:
            import axengine as axe
        except ImportError as exc:
            raise RuntimeError(
                "axengine is required for --backend axmodel/both. Install the matching "
                "AXERA pyaxengine wheel on the board."
            ) from exc
        if not hasattr(axe, "InferenceSession"):
            raise RuntimeError(
                "The imported axengine package does not expose InferenceSession. "
                "Run the axmodel stage on an AXERA target with the matching pyaxengine/runtime."
            )
        self.path = Path(path)
        self._session = axe.InferenceSession(str(self.path))
        actual_inputs: Sequence[Any] = []
        actual_outputs: Sequence[Any] = []
        try:
            actual_inputs = self._session.get_inputs() or []
        except (AttributeError, RuntimeError):
            pass
        try:
            actual_outputs = self._session.get_outputs() or []
        except (AttributeError, RuntimeError):
            pass

        # Prefer names reported by axengine.  This is required for experimental
        # four-input local-fixed models that retain ``audio_random_u`` while
        # keeping the accepted three-input argmax model backward compatible.
        if actual_inputs and all(getattr(item, "name", None) for item in actual_inputs):
            self._inputs = [
                NamedTensor(item.name, _tensor_shape(item)) for item in actual_inputs
            ]
        else:
            self._inputs = [
                NamedTensor(name, _tensor_shape(actual_inputs[index]) if index < len(actual_inputs) else None)
                for index, name in enumerate(input_names)
            ]
        if actual_outputs and all(getattr(item, "name", None) for item in actual_outputs):
            self._outputs = [NamedTensor(item.name, _tensor_shape(item)) for item in actual_outputs]
        else:
            self._outputs = [NamedTensor(name) for name in output_names]

    def run(self, _output_names: Sequence[str] | None, input_feed: Mapping[str, np.ndarray], *args: Any, **kwargs: Any) -> list[np.ndarray]:
        outputs = self._session.run(None, dict(input_feed))
        if isinstance(outputs, Mapping):
            missing = [item.name for item in self._outputs if item.name not in outputs]
            if missing:
                raise RuntimeError(f"{self.path.name}: axengine output dictionary is missing {missing}")
            return [np.asarray(outputs[item.name]) for item in self._outputs]
        if isinstance(outputs, np.ndarray):
            return [outputs]
        return [np.asarray(item) for item in outputs]

    def get_inputs(self) -> list[NamedTensor]:
        return self._inputs

    def get_outputs(self) -> list[NamedTensor]:
        return self._outputs


class TimingCollector:
    def __init__(self) -> None:
        self._values: dict[str, list[float]] = defaultdict(list)

    def add(self, model_key: str, elapsed_ms: float) -> None:
        self._values[model_key].append(float(elapsed_ms))

    def clear(self) -> None:
        self._values.clear()

    def report(self) -> dict[str, dict[str, float | int]]:
        result: dict[str, dict[str, float | int]] = {}
        for key, values in sorted(self._values.items()):
            total = float(sum(values))
            result[key] = {
                "calls": len(values),
                "total_ms": total,
                "mean_ms": total / len(values),
                "max_ms": float(max(values)),
            }
        return result


class TimedSession:
    def __init__(self, model_key: str, backend: str, session: Any, collector: TimingCollector) -> None:
        self.model_key = model_key
        self.backend = backend
        self._session = session
        self._collector = collector

    def run(self, output_names: Sequence[str] | None, input_feed: Mapping[str, np.ndarray], *args: Any, **kwargs: Any) -> Any:
        begin = time.perf_counter()
        try:
            return self._session.run(output_names, input_feed, *args, **kwargs)
        finally:
            self._collector.add(self.model_key, (time.perf_counter() - begin) * 1000.0)

    def get_inputs(self) -> Any:
        return self._session.get_inputs()

    def get_outputs(self) -> Any:
        return self._session.get_outputs()


def _model_paths(
    work_dir: Path,
    onnx_model_overrides: Mapping[str, Path] | None = None,
) -> dict[str, dict[str, Path]]:
    ptq_dir = work_dir / "ptq_onnx"
    axmodel_dir = work_dir / "axmodels"
    codec_static_dir = work_dir / "onnx_export" / "codec_static"
    paths = {
        "onnx": {
            "prefill": ptq_dir / "patched_moss_tts_prefill_finite_mask.onnx",
            "decode": ptq_dir / "moss_tts_decode_step.onnx",
            "local_decoder": ptq_dir / "moss_tts_local_decoder.onnx",
            "local_cached_step": ptq_dir / "moss_tts_local_cached_step.onnx",
            "local_fixed_sampled_frame": ptq_dir / "moss_tts_local_fixed_sampled_frame.onnx",
            # No accepted codec_encode axmodel exists; this is only used for a
            # user-supplied reference wav and is shared by both backends.
            "codec_encode": codec_static_dir / "moss_audio_tokenizer_encode.onnx",
            "codec_decode": ptq_dir / "moss_audio_tokenizer_decode_full.onnx",
            "codec_decode_step": ptq_dir / "patched_moss_audio_tokenizer_decode_step_no_scatternd.onnx",
        },
        "axmodel": {
            "prefill": axmodel_dir / "tts_prefill.axmodel",
            "decode": axmodel_dir / "tts_decode_step.axmodel",
            "local_decoder": axmodel_dir / "tts_local_decoder.axmodel",
            "local_cached_step": axmodel_dir / "tts_local_cached_step.axmodel",
            "local_fixed_sampled_frame": axmodel_dir / "tts_local_fixed_sampled_frame.axmodel",
            "codec_decode": axmodel_dir / "codec_decode.axmodel",
            "codec_decode_step": axmodel_dir / "codec_decode_step.axmodel",
        },
    }
    for key, value in (onnx_model_overrides or {}).items():
        if key not in paths["onnx"]:
            raise KeyError(f"Unsupported ONNX model override: {key}")
        paths["onnx"][key] = Path(value).expanduser().resolve()
    return paths


def _required_model_keys(sample_mode: str, needs_codec_encode: bool) -> list[str]:
    # Full8's fixed-frame path needs only the fixed local sampler.  The two
    # alternate local-decoder exports are intentionally not loaded unless the
    # caller selects a non-fixed mode.
    result = ["prefill", "decode"]
    result.append("local_fixed_sampled_frame" if sample_mode == "fixed" else "local_decoder")
    result.extend(["codec_decode", "codec_decode_step"])
    if needs_codec_encode:
        result.append("codec_encode")
    return result


def _interface_names(tts_meta: Mapping[str, Any], codec_meta: Mapping[str, Any], model_key: str) -> tuple[list[str], list[str]]:
    tts_onnx = tts_meta["onnx"]
    codec_onnx = codec_meta["onnx"]
    mapping: dict[str, tuple[Sequence[str], Sequence[str]]] = {
        "prefill": (
            ("input_ids", "attention_mask"),
            tts_onnx["prefill_output_names"],
        ),
        "decode": (tts_onnx["decode_input_names"], tts_onnx["decode_output_names"]),
        "local_decoder": (
            ("global_hidden", "text_token_id", "audio_prefix_token_ids"),
            ("text_logits", "audio_logits"),
        ),
        "local_cached_step": (tts_onnx["local_cached_input_names"], tts_onnx["local_cached_output_names"]),
        # patch_08 removes audio_random_u and uses an argmax audio decision.
        "local_fixed_sampled_frame": (
            ("global_hidden", "repetition_seen_mask", "assistant_random_u"),
            tts_onnx["local_fixed_sampled_frame_output_names"],
        ),
        "codec_encode": (codec_onnx["encode_input_names"], codec_onnx["encode_output_names"]),
        "codec_decode": (codec_onnx["decode_input_names"], codec_onnx["decode_output_names"]),
        "codec_decode_step": (codec_onnx["decode_step_input_names"], codec_onnx["decode_step_output_names"]),
    }
    try:
        inputs, outputs = mapping[model_key]
    except KeyError as exc:
        raise KeyError(f"No interface metadata for {model_key}") from exc
    return list(inputs), list(outputs)


def make_runtime_class(full8_base: Any) -> type[Any]:
    class ComparableFull8Runtime(full8_base):
        def __init__(
            self,
            *,
            work_dir: Path,
            backend: str,
            thread_count: int,
            max_new_frames: int,
            sample_mode: str,
            needs_codec_encode: bool,
            candidate_axmodel_dir: Path | None = None,
            onnx_model_overrides: Mapping[str, Path] | None = None,
        ) -> None:
            self.compare_work_dir = Path(work_dir).resolve()
            self.compare_backend = str(backend)
            self.compare_sample_mode = str(sample_mode)
            self.compare_needs_codec_encode = bool(needs_codec_encode)
            self.compare_candidate_axmodel_dir = (
                Path(candidate_axmodel_dir).resolve() if candidate_axmodel_dir is not None else None
            )
            self.compare_onnx_model_overrides = {
                str(key): Path(value).expanduser().resolve()
                for key, value in (onnx_model_overrides or {}).items()
            }
            self.timing_collector = TimingCollector()
            self.loaded_model_paths: dict[str, Path] = {}
            model_dir = self.compare_work_dir / "onnx_export" / "tts_full8"
            super().__init__(
                model_dir=model_dir,
                thread_count=thread_count,
                max_new_frames=max_new_frames,
                sample_mode=sample_mode,
                execution_provider="cpu",
                output_dir=self.compare_work_dir / ".full_chain_unused_output",
            )

        def _create_sessions(self) -> dict[str, Any]:
            paths = _model_paths(
                self.compare_work_dir,
                onnx_model_overrides=self.compare_onnx_model_overrides,
            )
            keys = _required_model_keys(self.compare_sample_mode, self.compare_needs_codec_encode)
            sessions: dict[str, Any] = {}
            for key in keys:
                if self.compare_backend == "onnx" or key == "codec_encode":
                    path = paths["onnx"][key]
                    if not path.is_file():
                        raise FileNotFoundError(f"{key}: ONNX model is missing: {path}")
                    raw_session = self._session(path)
                    label = "onnx" if self.compare_backend == "onnx" else "onnx_shared"
                elif self.compare_backend == "axmodel":
                    path = paths["axmodel"][key]
                    if self.compare_candidate_axmodel_dir is not None:
                        candidate_path = self.compare_candidate_axmodel_dir / path.name
                        if candidate_path.is_file():
                            path = candidate_path
                    if not path.is_file():
                        raise FileNotFoundError(f"{key}: axmodel is missing: {path}")
                    inputs, outputs = _interface_names(self.tts_meta, self.codec_meta, key)
                    raw_session = AxmodelSession(path, inputs, outputs)
                    label = "axmodel"
                else:
                    raise ValueError(f"Unsupported backend: {self.compare_backend}")
                self.loaded_model_paths[key] = path
                sessions[key] = TimedSession(key, label, raw_session, self.timing_collector)
            return sessions

        def warmup(self) -> None:
            """Warm up static models with a statically padded prefill request.

            ``OrtCpuRuntime.warmup`` feeds the raw prompt length directly.  The
            Full8 prefill graph is fixed at 512 tokens, so that inherited method
            fails before it reaches any model.  Keep warmup's coverage while
            using the exact padding rule of the real generation path.
            """
            voice = self.list_builtin_voices()[0]
            text_sample = self.list_text_samples()[0]
            request_rows = self.build_voice_clone_request_rows(
                voice["prompt_audio_codes"], text_sample["text_token_ids"]
            )
            padded_rows, actual_prefill_length = self._pad_request_rows(request_rows)
            outputs = self.sessions["prefill"].run(
                None,
                {
                    "input_ids": np.asarray([padded_rows["inputIds"]], dtype=np.int32),
                    "attention_mask": np.asarray(padded_rows["attentionMask"], dtype=np.int32),
                },
            )
            output_names = [output.name for output in self.sessions["prefill"].get_outputs()]
            named_outputs = dict(zip(output_names, outputs, strict=True))
            global_hidden = np.asarray(named_outputs["global_hidden"], dtype=np.float32)[
                :, actual_prefill_length - 1, :
            ]
            n_vq = int(self.manifest["tts_config"]["n_vq"])
            if (
                "local_fixed_sampled_frame" in self.sessions
                and self.manifest["generation_defaults"]["sample_mode"] == "fixed"
            ):
                self.run_local_fixed_sampled_frame(
                    global_hidden, previous_token_sets_by_channel=[set() for _ in range(n_vq)]
                )
            elif "local_decoder" in self.sessions:
                self.run_local_decoder(
                    global_hidden, self.manifest["tts_config"]["audio_assistant_slot_token_id"], []
                )
            empty_frames = [[0] * n_vq]
            self.decode_full_audio(empty_frames)
            self.codec_streaming_session.reset()
            self.codec_streaming_session.run_frames(empty_frames)
            self.codec_streaming_session.reset()

    return ComparableFull8Runtime


def _configure_generation(runtime: Any, args: argparse.Namespace, normalize_sample_mode: Any) -> str:
    mode = normalize_sample_mode(args.sample_mode, raw_do_sample=args.sample_mode != "greedy")
    runtime.manifest["generation_defaults"]["max_new_frames"] = int(args.max_new_frames)
    runtime.manifest["generation_defaults"]["sample_mode"] = mode
    runtime.manifest["generation_defaults"]["do_sample"] = mode != "greedy"
    greedy_prefix_frames = int(getattr(args, "greedy_prefix_frames", 0))
    if greedy_prefix_frames < 0:
        raise ValueError("greedy_prefix_frames must be non-negative")
    runtime.local_fixed_greedy_prefix_frames = greedy_prefix_frames
    assistant_random_u = getattr(args, "assistant_random_u", None)
    if assistant_random_u is not None:
        assistant_random_u = float(assistant_random_u)
        if not 0.0 <= assistant_random_u < 1.0:
            raise ValueError("assistant_random_u must be in [0, 1)")
    runtime.local_fixed_assistant_random_u = assistant_random_u
    runtime.rng = np.random.default_rng(int(args.seed))
    return mode


def _run_backend(
    runtime: Any,
    *,
    prepared_text: str,
    text_chunks: Sequence[str],
    prompt_audio_codes: list[list[int]],
    report_dir: Path,
    backend: str,
    concat_waveforms: Any,
    write_wav: Any,
) -> dict[str, Any]:
    all_waveforms: list[np.ndarray] = []
    all_frames: list[list[int]] = []
    chunk_records: list[dict[str, Any]] = []
    sample_rate = int(runtime.codec_meta["codec_config"]["sample_rate"])
    channels = int(runtime.codec_meta["codec_config"]["channels"])
    begin = time.perf_counter()
    for chunk_index, chunk_text in enumerate(text_chunks):
        result = runtime.synthesize_single_chunk(
            text=str(chunk_text), prompt_audio_codes=prompt_audio_codes, streaming=False
        )
        waveform = np.asarray(result["waveform"], dtype=np.float32)
        frames = [list(map(int, row)) for row in result["generated_frames"]]
        all_waveforms.append(waveform)
        all_frames.extend(frames)
        chunk_records.append(
            {
                "index": chunk_index,
                "text": str(chunk_text),
                "text_token_count": len(result["text_token_ids"]),
                "generated_frame_count": len(frames),
                "audio_samples": int(waveform.shape[0]),
            }
        )
        if chunk_index < len(text_chunks) - 1:
            pause_seconds = runtime.estimate_voice_clone_inter_chunk_pause_seconds(str(chunk_text))
            pause_samples = max(0, int(round(sample_rate * pause_seconds)))
            if pause_samples:
                all_waveforms.append(np.zeros((pause_samples, channels), dtype=np.float32))
    elapsed_ms = (time.perf_counter() - begin) * 1000.0
    waveform = np.asarray(concat_waveforms(all_waveforms), dtype=np.float32)
    token_ids = np.asarray(all_frames, dtype=np.int32).reshape((-1, N_VQ)) if all_frames else np.empty((0, N_VQ), dtype=np.int32)
    wav_path = write_wav(report_dir / f"{backend}.wav", waveform, sample_rate)
    token_path = report_dir / f"{backend}_audio_tokens.npy"
    waveform_path = report_dir / f"{backend}_waveform.npy"
    np.save(token_path, token_ids, allow_pickle=False)
    np.save(waveform_path, waveform, allow_pickle=False)
    return {
        "backend": backend,
        "prepared_text": prepared_text,
        "audio_path": str(wav_path),
        "audio_token_path": str(token_path),
        "waveform_path": str(waveform_path),
        "sample_rate": sample_rate,
        "channels": channels,
        "frame_count": int(token_ids.shape[0]),
        "audio_samples": int(waveform.shape[0]),
        "end_to_end_ms": elapsed_ms,
        "session_timing_ms": runtime.timing_collector.report(),
        "loaded_models": {key: str(value) for key, value in sorted(runtime.loaded_model_paths.items())},
        "chunks": chunk_records,
        # Kept in memory only until the common comparison below is complete.
        "_waveform": waveform,
        "_tokens": token_ids,
    }


def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / denominator)


def _pcm16(values: np.ndarray) -> np.ndarray:
    return np.round(np.clip(np.asarray(values, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)


def _compare_tokens(reference: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(reference, dtype=np.int32).reshape((-1, N_VQ))
    got = np.asarray(actual, dtype=np.int32).reshape((-1, N_VQ))
    common_count = min(len(ref), len(got))
    ref_common = ref[:common_count]
    got_common = got[:common_count]
    if common_count:
        frame_equal = np.all(ref_common == got_common, axis=1)
        first_divergence = next((int(index) for index, equal in enumerate(frame_equal) if not bool(equal)), None)
        token_exact = float(np.mean(ref_common == got_common))
        frame_exact = float(np.mean(frame_equal))
    else:
        first_divergence = None
        token_exact = 1.0 if len(ref) == len(got) else 0.0
        frame_exact = token_exact
    return {
        "onnx_frame_count": int(len(ref)),
        "axmodel_frame_count": int(len(got)),
        "common_frame_count": int(common_count),
        "all_frames_exact": bool(np.array_equal(ref, got)),
        "frame_exact_match_rate_common": frame_exact,
        "token_exact_match_rate_common": token_exact,
        "first_diverging_frame": first_divergence,
    }


def _compare_audio(reference: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(reference, dtype=np.float32)
    got = np.asarray(actual, dtype=np.float32)
    if ref.ndim != 2 or got.ndim != 2:
        raise ValueError(f"Expected waveform [samples, channels], got ONNX={ref.shape}, axmodel={got.shape}")
    common_samples = min(ref.shape[0], got.shape[0])
    common_channels = min(ref.shape[1], got.shape[1])
    ref_common = ref[:common_samples, :common_channels]
    got_common = got[:common_samples, :common_channels]
    if ref_common.size:
        difference = np.asarray(ref_common, dtype=np.float64) - np.asarray(got_common, dtype=np.float64)
        cosine = _cosine(ref_common, got_common)
        mse = float(np.mean(np.square(difference)))
        max_abs = float(np.max(np.abs(difference)))
        float_exact = float(np.mean(ref_common == got_common))
        pcm_exact = float(np.mean(_pcm16(ref_common) == _pcm16(got_common)))
    else:
        cosine = 1.0 if ref.shape == got.shape else 0.0
        mse = 0.0 if ref.shape == got.shape else None
        max_abs = 0.0 if ref.shape == got.shape else None
        float_exact = 1.0 if ref.shape == got.shape else 0.0
        pcm_exact = float_exact
    return {
        "onnx_shape": list(ref.shape),
        "axmodel_shape": list(got.shape),
        "common_shape": [int(common_samples), int(common_channels)],
        "cosine_common": cosine,
        "mse_common": mse,
        "max_abs_common": max_abs,
        "float_exact_match_rate_common": float_exact,
        "pcm16_exact_match_rate_common": pcm_exact,
        "all_samples_exact": bool(np.array_equal(ref, got)),
    }


def _serializable_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if not key.startswith("_")}


def _unexecuted_models(sample_mode: str, prompt_audio_path: str | None) -> dict[str, str]:
    reasons = {
        "tts_local_cached_step": "The Full8 fixed-frame runtime does not dispatch this alternate host-sampling export.",
        "codec_decode_step": "streaming=false uses codec_decode (full decode); decode_step was already validated separately.",
    }
    if sample_mode == "fixed":
        reasons["tts_local_decoder"] = "sample_mode=fixed dispatches tts_local_fixed_sampled_frame instead."
    else:
        reasons["tts_local_fixed_sampled_frame"] = f"sample_mode={sample_mode} dispatches tts_local_decoder instead."
    if not prompt_audio_path:
        reasons["codec_encode"] = "An embedded voice provides prompt codes; no reference wav was supplied."
    else:
        reasons["codec_encode"] = "The reference wav is encoded once by ONNX Runtime and prompt codes are shared by both backends."
    return reasons


def _print_summary(report: Mapping[str, Any]) -> None:
    onnx = report["backends"]["onnx"]
    axmodel = report["backends"]["axmodel"]
    tokens = report["comparison"]["audio_tokens"]
    audio = report["comparison"]["audio"]
    print(
        f"[ONNX]    frames={onnx['frame_count']} samples={onnx['audio_samples']} "
        f"end_to_end={onnx['end_to_end_ms']:.2f}ms"
    )
    print(
        f"[AXMODEL] frames={axmodel['frame_count']} samples={axmodel['audio_samples']} "
        f"end_to_end={axmodel['end_to_end_ms']:.2f}ms"
    )
    speedup = report["comparison"]["speedup"]
    if speedup is not None:
        print(f"[SPEEDUP] axmodel versus ONNX: {speedup:.2f}x")
    print(
        "[TOKENS] "
        f"frame_exact={tokens['frame_exact_match_rate_common']:.6f} "
        f"token_exact={tokens['token_exact_match_rate_common']:.6f} "
        f"first_diverging_frame={tokens['first_diverging_frame']}"
    )
    cosine = audio["cosine_common"]
    cosine_text = "N/A" if cosine is None else f"{cosine:.8f}"
    print(
        "[AUDIO]  "
        f"cosine={cosine_text} mse={audio['mse_common']} max_abs={audio['max_abs_common']} "
        f"pcm16_exact={audio['pcm16_exact_match_rate_common']:.6f}"
    )
    state = "PASS" if report["comparison"]["audio_passed_threshold"] else "WARN"
    print(f"[{state}] audio cosine threshold={report['comparison']['min_audio_cosine']:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a complete fixed-shape MOSS-TTS inference chain on the AXERA board.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="quant_v2_u16 directory")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="text to synthesize")
    parser.add_argument("--voice", default="Junhao", help="embedded voice name when no --prompt-audio-path is supplied")
    parser.add_argument("--prompt-audio-path", default=None, help="optional voice-clone reference wav; encoded once with ONNX")
    parser.add_argument("--max-new-frames", type=int, default=32, help="generation-frame cap for the smoke comparison")
    parser.add_argument("--seed", type=int, default=1234, help="seed for any sampler input")
    parser.add_argument(
        "--greedy-prefix-frames",
        type=int,
        default=0,
        help="use top-1 audio sampling for the first N fixed-sampler frames, then resume seeded sampling",
    )
    parser.add_argument("--sample-mode", choices=("fixed", "greedy", "full"), default="fixed")
    parser.add_argument("--voice-clone-max-text-tokens", type=int, default=75)
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU intra-op threads")
    parser.add_argument("--enable-wetext", action="store_true", help="enable the optional WeText normalization pipeline")
    parser.add_argument("--warmup", action="store_true", help="warm up each backend before the measured run")
    parser.add_argument("--min-audio-cosine", type=float, default=0.98, help="audio cosine displayed as PASS/WARN")
    parser.add_argument("--strict", action="store_true", help="return non-zero when audio cosine is below --min-audio-cosine")
    parser.add_argument(
        "--backend",
        choices=("both", "onnx", "axmodel"),
        default="onnx",
        help="legacy in-process mode; use run_onnx_reference.sh then run_axmodel_board.sh for normal A/B work",
    )
    parser.add_argument("--report-dir", type=Path, default=None, help="default: reports/full_chain_compare/<timestamp>")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_new_frames <= 0:
        raise ValueError("--max-new-frames must be positive")
    if args.voice_clone_max_text_tokens <= 0:
        raise ValueError("--voice-clone-max-text-tokens must be positive")
    if not 0.0 <= args.min_audio_cosine <= 1.0:
        raise ValueError("--min-audio-cosine must be in [0, 1]")
    work_dir = args.work_dir.expanduser().resolve()
    if not work_dir.is_dir():
        raise FileNotFoundError(f"--work-dir does not exist: {work_dir}")
    report_dir = (
        args.report_dir.expanduser().resolve()
        if args.report_dir
        else work_dir / "reports" / "full_chain_compare" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    report_dir.mkdir(parents=True, exist_ok=False)

    full8_base, concat_waveforms, _merge_audio, write_wav, runtime_constants = _import_project_runtime(work_dir)
    sample_mode_fixed, normalize_sample_mode = runtime_constants
    del sample_mode_fixed  # Keeps the import explicit while avoiding a magic runtime dependency.
    normalized_mode = normalize_sample_mode(args.sample_mode, raw_do_sample=args.sample_mode != "greedy")
    runtime_class = make_runtime_class(full8_base)
    need_reference_encode = bool(args.prompt_audio_path)
    started_at = datetime.now(timezone.utc).isoformat()
    backend_results: dict[str, dict[str, Any]] = {}
    prepared_text = ""
    text_chunks: list[str] = []
    prompt_audio_codes: list[list[int]] = []
    shared_reference: dict[str, Any] = {"codec_encode_backend": "not_used_builtin_voice"}

    def create_runtime(backend: str, needs_codec_encode: bool) -> Any:
        return runtime_class(
            work_dir=work_dir,
            backend=backend,
            thread_count=args.threads,
            max_new_frames=args.max_new_frames,
            sample_mode=normalized_mode,
            needs_codec_encode=needs_codec_encode,
        )

    if args.backend in {"both", "onnx"}:
        onnx_runtime = create_runtime("onnx", need_reference_encode)
        _configure_generation(onnx_runtime, args, normalize_sample_mode)
        prepared = onnx_runtime.prepare_synthesis_text(
            text=args.text,
            voice=args.voice,
            enable_wetext=bool(args.enable_wetext),
            enable_normalize_tts_text=True,
        )
        prepared_text = str(prepared["text"])
        text_chunks = onnx_runtime.split_voice_clone_text(
            prepared_text, max_tokens=int(args.voice_clone_max_text_tokens)
        )
        if need_reference_encode:
            reference_begin = time.perf_counter()
            prompt_audio_codes = onnx_runtime.encode_reference_audio(args.prompt_audio_path)
            shared_reference = {
                "codec_encode_backend": "onnx_shared",
                "prompt_audio_path": str(Path(args.prompt_audio_path).expanduser().resolve()),
                "prompt_frame_count": len(prompt_audio_codes),
                "onnx_codec_encode_ms": (time.perf_counter() - reference_begin) * 1000.0,
            }
            # The reference encoding is a setup operation, not part of either
            # generation run.  Keep its timing in the separate report field.
            onnx_runtime.timing_collector.clear()
        else:
            prompt_audio_codes = onnx_runtime.resolve_prompt_audio_codes(voice=args.voice, prompt_audio_path=None)
            shared_reference["voice"] = args.voice
            shared_reference["prompt_frame_count"] = len(prompt_audio_codes)
        if args.warmup:
            onnx_runtime.warmup()
            onnx_runtime.timing_collector.clear()
            _configure_generation(onnx_runtime, args, normalize_sample_mode)
        backend_results["onnx"] = _run_backend(
            onnx_runtime,
            prepared_text=prepared_text,
            text_chunks=text_chunks,
            prompt_audio_codes=prompt_audio_codes,
            report_dir=report_dir,
            backend="onnx",
            concat_waveforms=concat_waveforms,
            write_wav=write_wav,
        )
        del onnx_runtime
        gc.collect()

    if args.backend in {"both", "axmodel"}:
        # For --backend axmodel alone, instantiate a short-lived ONNX runtime
        # only to prepare text/prompt codes; normal board use is --backend both.
        if not prepared_text:
            prep_runtime = create_runtime("onnx", need_reference_encode)
            _configure_generation(prep_runtime, args, normalize_sample_mode)
            prepared = prep_runtime.prepare_synthesis_text(
                text=args.text,
                voice=args.voice,
                enable_wetext=bool(args.enable_wetext),
                enable_normalize_tts_text=True,
            )
            prepared_text = str(prepared["text"])
            text_chunks = prep_runtime.split_voice_clone_text(
                prepared_text, max_tokens=int(args.voice_clone_max_text_tokens)
            )
            if need_reference_encode:
                reference_begin = time.perf_counter()
                prompt_audio_codes = prep_runtime.encode_reference_audio(args.prompt_audio_path)
                shared_reference = {
                    "codec_encode_backend": "onnx_shared",
                    "prompt_audio_path": str(Path(args.prompt_audio_path).expanduser().resolve()),
                    "prompt_frame_count": len(prompt_audio_codes),
                    "onnx_codec_encode_ms": (time.perf_counter() - reference_begin) * 1000.0,
                }
            else:
                prompt_audio_codes = prep_runtime.resolve_prompt_audio_codes(voice=args.voice, prompt_audio_path=None)
                shared_reference.update({"voice": args.voice, "prompt_frame_count": len(prompt_audio_codes)})
            del prep_runtime
            gc.collect()
        ax_runtime = create_runtime("axmodel", False)
        _configure_generation(ax_runtime, args, normalize_sample_mode)
        if args.warmup:
            ax_runtime.warmup()
            ax_runtime.timing_collector.clear()
            _configure_generation(ax_runtime, args, normalize_sample_mode)
        backend_results["axmodel"] = _run_backend(
            ax_runtime,
            prepared_text=prepared_text,
            text_chunks=text_chunks,
            prompt_audio_codes=prompt_audio_codes,
            report_dir=report_dir,
            backend="axmodel",
            concat_waveforms=concat_waveforms,
            write_wav=write_wav,
        )
        del ax_runtime
        gc.collect()

    report: dict[str, Any] = {
        "format_version": 1,
        "kind": "moss_tts_full_chain_onnx_axmodel_compare",
        "created_at_utc": started_at,
        "work_dir": str(work_dir),
        "report_dir": str(report_dir),
        "configuration": {
            "text": args.text,
            "prepared_text": prepared_text,
            "voice": args.voice,
            "sample_mode": normalized_mode,
            "seed": int(args.seed),
            "max_new_frames": int(args.max_new_frames),
            "streaming": False,
            "text_chunks": text_chunks,
            "warmup": bool(args.warmup),
            "onnx_threads": int(args.threads),
        },
        "reference_audio": shared_reference,
        "backends": {key: _serializable_result(value) for key, value in backend_results.items()},
        "models_not_executed_by_this_mode": _unexecuted_models(normalized_mode, args.prompt_audio_path),
    }
    if {"onnx", "axmodel"}.issubset(backend_results):
        onnx_result = backend_results["onnx"]
        axmodel_result = backend_results["axmodel"]
        audio = _compare_audio(onnx_result["_waveform"], axmodel_result["_waveform"])
        cosine = audio["cosine_common"]
        audio_passed = cosine is not None and float(cosine) >= float(args.min_audio_cosine)
        speedup = (
            float(onnx_result["end_to_end_ms"]) / float(axmodel_result["end_to_end_ms"])
            if float(axmodel_result["end_to_end_ms"]) > 0
            else None
        )
        report["comparison"] = {
            "audio_tokens": _compare_tokens(onnx_result["_tokens"], axmodel_result["_tokens"]),
            "audio": audio,
            "onnx_end_to_end_ms": onnx_result["end_to_end_ms"],
            "axmodel_end_to_end_ms": axmodel_result["end_to_end_ms"],
            "speedup": speedup,
            "min_audio_cosine": float(args.min_audio_cosine),
            "audio_passed_threshold": audio_passed,
        }
    report_path = report_dir / "full_chain_compare.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if "comparison" in report:
        _print_summary(report)
    else:
        print(f"[{args.backend.upper()}] completed. A/B metrics require --backend both.")
    print(f"Report JSON: {report_path}")
    for key, value in backend_results.items():
        print(f"{key} wav: {value['audio_path']}")
        print(f"{key} tokens: {value['audio_token_path']}")
    if args.strict and "comparison" in report and not report["comparison"]["audio_passed_threshold"]:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
