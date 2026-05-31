"""Patched full8 static ONNX runtime helpers."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

# 将 MOSS-TTS-Nano 加入 Python 搜索路径
_MOSS_TTS_NANO_DIR = Path(__file__).resolve().parents[1] / "MOSS-TTS-Nano"
if str(_MOSS_TTS_NANO_DIR) not in sys.path:
    sys.path.insert(0, str(_MOSS_TTS_NANO_DIR))

from onnx_tts_runtime import OnnxTtsRuntime  # noqa: E402
from ort_cpu_runtime import (  # noqa: E402
    CodecStreamingDecodeSession,
    SAMPLE_MODE_FIXED,
    _extract_last_hidden,
    _flatten2d_int32,
    _flatten3d_int32,
    _sample_assistant_text_token,
    _sample_audio_token,
)

logger = logging.getLogger(__name__)


class StaticCodecStreamingDecodeSession(CodecStreamingDecodeSession):
    def __post_init__(self) -> None:
        self.static_code_len = int(self.codec_meta.get("static_shapes", {}).get("decode_step_code_length", 0) or 0)
        super().__post_init__()

    def run_frames(self, frame_rows: list[list[int]]):
        if self.static_code_len <= 0:
            return super().run_frames(frame_rows)
        if not frame_rows:
            return None
        if len(frame_rows) > self.static_code_len:
            merged_audio = []
            total_length = 0
            for start in range(0, len(frame_rows), self.static_code_len):
                decoded = self.run_frames(frame_rows[start : start + self.static_code_len])
                if decoded is None:
                    continue
                audio, audio_length = decoded
                merged_audio.append(audio[:, :, :audio_length])
                total_length += int(audio_length)
            if not merged_audio:
                return None
            return np.concatenate(merged_audio, axis=2), total_length
        num_quantizers = int(self.codec_meta["codec_config"]["num_quantizers"])
        audio_codes = np.zeros((1, self.static_code_len, num_quantizers), dtype=np.int32)
        for frame_index, frame_row in enumerate(frame_rows):
            for channel_index in range(num_quantizers):
                audio_codes[0, frame_index, channel_index] = int(frame_row[channel_index] if channel_index < len(frame_row) else 0)
        feeds = {
            "audio_codes": audio_codes,
            "audio_code_lengths": np.asarray([len(frame_rows)], dtype=np.int32),
        }
        feeds.update(self.state_feeds)
        outputs = self.session.run(None, feeds)
        output_names = [output.name for output in self.session.get_outputs()]
        named_outputs = dict(zip(output_names, outputs, strict=True))
        for spec in self.transformer_specs:
            self.state_feeds[str(spec["input_name"])] = named_outputs[str(spec["output_name"])]
        for spec in self.attention_specs:
            self.state_feeds[str(spec["offset_input_name"])] = named_outputs[str(spec["offset_output_name"])]
            self.state_feeds[str(spec["cached_keys_input_name"])] = named_outputs[str(spec["cached_keys_output_name"])]
            self.state_feeds[str(spec["cached_values_input_name"])] = named_outputs[str(spec["cached_values_output_name"])]
            self.state_feeds[str(spec["cached_positions_input_name"])] = named_outputs[str(spec["cached_positions_output_name"])]
        return named_outputs["audio"], int(named_outputs["audio_lengths"].reshape(-1)[0])


class StaticOnnxTtsRuntime(OnnxTtsRuntime):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.tts_static_shapes = dict(self.tts_meta.get("static_shapes", {}))
        self.codec_static_shapes = dict(self.codec_meta.get("static_shapes", {}))
        self.codec_streaming_session = StaticCodecStreamingDecodeSession(
            codec_meta=self.codec_meta,
            session=self.sessions["codec_decode_step"],
        )

    def _static_prefill_length(self) -> int | None:
        value = self.tts_static_shapes.get("prefill_seq")
        return None if value is None else int(value)

    def _static_encode_waveform_length(self) -> int | None:
        value = self.codec_static_shapes.get("waveform_length")
        return None if value is None else int(value)

    def _static_decode_code_length(self) -> int | None:
        value = self.codec_static_shapes.get("decode_code_length")
        return None if value is None else int(value)

    def _static_decode_step_code_length(self) -> int | None:
        value = self.codec_static_shapes.get("decode_step_code_length")
        return None if value is None else int(value)

    def _pad_request_rows(self, request_rows: dict[str, list[list[int]]]) -> tuple[dict[str, list[list[int]]], int]:
        static_len = self._static_prefill_length()
        if static_len is None:
            return request_rows, len(request_rows["inputIds"])
        actual_len = len(request_rows["inputIds"])
        if actual_len > static_len:
            raise ValueError(
                f"static prefill_seq={static_len} is smaller than request length={actual_len}. "
                "Re-export with a larger --sample-seq-len or reduce prompt/text length."
            )
        if actual_len == static_len:
            return request_rows, actual_len
        row_width = int(self.manifest["tts_config"]["n_vq"]) + 1
        pad_row = [int(self.manifest["tts_config"]["audio_pad_token_id"])] * row_width
        pad_row[0] = int(self.manifest["tts_config"]["pad_token_id"])
        padded_rows = [list(row) for row in request_rows["inputIds"]]
        padded_rows.extend([list(pad_row) for _ in range(static_len - actual_len)])
        padded_mask = [1] * actual_len + [0] * (static_len - actual_len)
        return {"inputIds": padded_rows, "attentionMask": [padded_mask]}, actual_len

    def encode_reference_audio(self, reference_audio_path: str | Path) -> list[list[int]]:
        waveform = super()._load_reference_audio(reference_audio_path)
        static_len = self._static_encode_waveform_length()
        waveform_length = int(waveform.shape[-1])
        if static_len is None:
            return super().encode_reference_audio(reference_audio_path)
        if static_len <= 0:
            raise ValueError(f"Invalid static codec waveform_length={static_len}")
        num_quantizers = int(self.codec_meta["codec_config"]["num_quantizers"])
        prompt_audio_codes: list[list[int]] = []
        output_names = [output.name for output in self.sessions["codec_encode"].get_outputs()]
        for start in range(0, waveform_length, static_len):
            chunk = waveform[..., start : start + static_len]
            chunk_length = int(chunk.shape[-1])
            if chunk_length <= 0:
                continue
            if chunk_length < static_len:
                padded = np.zeros((*waveform.shape[:-1], static_len), dtype=np.float32)
                padded[..., :chunk_length] = chunk
                chunk = padded
            outputs = self.sessions["codec_encode"].run(
                None,
                {
                    "waveform": chunk,
                    "input_lengths": np.asarray([chunk_length], dtype=np.int32),
                },
            )
            named_outputs = dict(zip(output_names, outputs, strict=True))
            audio_codes = np.asarray(named_outputs["audio_codes"], dtype=np.int32)
            audio_code_lengths = np.asarray(named_outputs["audio_code_lengths"], dtype=np.int32)
            code_length = int(audio_code_lengths.reshape(-1)[0])
            for frame_index in range(code_length):
                prompt_audio_codes.append(
                    [int(audio_codes[0, frame_index, quantizer_index]) for quantizer_index in range(num_quantizers)]
                )
        return prompt_audio_codes

    def decode_full_audio(self, generated_frames: list[list[int]]):
        static_len = self._static_decode_code_length()
        if static_len is None:
            return super().decode_full_audio(generated_frames)
        if not generated_frames:
            return [], 0
        if len(generated_frames) > static_len:
            raise ValueError(
                f"static decode_code_length={static_len} is smaller than generated frame count={len(generated_frames)}. "
                "Use streaming decode or re-export with a larger --decode-code-len."
            )
        n_vq = int(self.manifest["tts_config"]["n_vq"])
        audio_codes = np.zeros((1, static_len, n_vq), dtype=np.int32)
        for frame_index, frame in enumerate(generated_frames):
            for channel_index in range(n_vq):
                audio_codes[0, frame_index, channel_index] = int(frame[channel_index] if channel_index < len(frame) else 0)
        outputs = self.sessions["codec_decode"].run(
            None,
            {
                "audio_codes": audio_codes,
                "audio_code_lengths": np.asarray([len(generated_frames)], dtype=np.int32),
            },
        )
        output_names = [output.name for output in self.sessions["codec_decode"].get_outputs()]
        named_outputs = dict(zip(output_names, outputs, strict=True))
        audio_length = int(named_outputs["audio_lengths"].reshape(-1)[0])
        from ort_cpu_runtime import _slice_channel_major_audio

        return _slice_channel_major_audio(named_outputs["audio"], 0, audio_length), audio_length

    def synthesize(self, *args, **kwargs):
        if bool(kwargs.get("streaming", False)) and (self._static_decode_step_code_length() or 0) > 1:
            logging.warning(
                "static codec decode_step requires fixed %s-frame chunks; using full decode for final audio quality",
                self._static_decode_step_code_length(),
            )
            kwargs["streaming"] = False
        return super().synthesize(*args, **kwargs)

    def generate_audio_frames(self, request_rows, on_frame=None):
        padded_rows, actual_prefill_length = self._pad_request_rows(request_rows)
        return self._generate_audio_frames_with_actual_prefill(
            padded_rows,
            actual_prefill_length=actual_prefill_length,
            on_frame=on_frame,
        )


# ── Full8StaticOnnxTtsRuntime ──────────────────────────────────────────────

class Full8StaticOnnxTtsRuntime(StaticOnnxTtsRuntime):
    """
    适配 ptq_build_full8 修改 ONNX 的推理 Runtime。
    decode_step 固定 KV-cache 形状（512），推理时补零、截取。
    """

    def _infer_kv_lens(self) -> tuple[int, int]:
        decode_session = self.sessions.get("decode")
        if decode_session is None:
            return 512, 24
        try:
            past_seq = int(decode_session.get_inputs()[2].shape[1])
        except (AttributeError, IndexError):
            past_seq = 512
        local_session = self.sessions.get("local_cached_step")
        if local_session is None:
            return past_seq, 24
        try:
            local_past_seq = int(local_session.get_inputs()[6].shape[1])
        except (AttributeError, IndexError):
            local_past_seq = 24
        return past_seq, local_past_seq

    def run_local_fixed_sampled_frame(
        self,
        global_hidden: np.ndarray,
        *,
        previous_token_sets_by_channel: list[set[int]],
    ) -> tuple[bool, list[int]]:
        """Override: supports both greedy-patched ONNX (2 inputs, patch_06) and
        original ONNX (4 inputs).

        For 4-input ONNX, keep the same random sampling semantics as the official
        ONNX runtime so host and board inference remain behaviorally aligned.
        """
        n_vq = int(self.manifest["tts_config"]["n_vq"])
        codebook_size = int(self.tts_meta["model_config"]["audio_codebook_sizes"][0])
        rep_mask = np.zeros((1, n_vq, codebook_size), dtype=np.int32)
        for ci, token_set in enumerate(previous_token_sets_by_channel):
            for tid in token_set:
                if 0 <= tid < codebook_size:
                    rep_mask[0, ci, tid] = 1

        session = self.sessions["local_fixed_sampled_frame"]
        input_feed: dict[str, np.ndarray] = {
            "global_hidden": global_hidden.astype(np.float32, copy=False),
            "repetition_seen_mask": rep_mask,
        }
        # For original 4-input ONNX, mirror the official runtime:
        # - assistant_random_u: random → should_continue / stop decision
        # - audio_random_u: random     → per-codebook audio token sampling
        session_input_names = {inp.name for inp in session.get_inputs()}
        rng = getattr(self, "rng", None)
        if "assistant_random_u" in session_input_names:
            asst_u = rng.random() if rng is not None else np.random.uniform()
            input_feed["assistant_random_u"] = np.array([asst_u], dtype=np.float32)
        if "audio_random_u" in session_input_names:
            audio_random_u = [
                min(0.99999994, max(0.0, float(rng.random() if rng is not None else np.random.uniform())))
                for _ in range(n_vq)
            ]
            input_feed["audio_random_u"] = np.asarray([audio_random_u], dtype=np.float32)

        outputs = session.run(None, input_feed)
        out_names = [o.name for o in session.get_outputs()]
        named = dict(zip(out_names, outputs, strict=True))
        frame_ids = np.asarray(named["frame_token_ids"]).reshape(-1).astype(np.int32).tolist()
        should_continue = bool(int(np.asarray(named["should_continue"]).reshape(-1)[0]))
        return should_continue, [int(x) for x in frame_ids]

    def _pad_kv(self, kv_dict: dict, target_len: int,
                present_to_past_map: dict | None = None) -> dict:
        result = {}
        for key, val in kv_dict.items():
            cur = val.shape[1]
            if cur > target_len:
                padded = val[:, :target_len, :, :].astype(np.float32)
            elif cur < target_len:
                pad = np.zeros((1, target_len - cur, *val.shape[2:]), dtype=np.float32)
                padded = np.concatenate([val.astype(np.float32), pad], axis=1)
            else:
                padded = val.astype(np.float32)
            out_key = key if present_to_past_map is None else present_to_past_map.get(key, key)
            result[out_key] = padded
        return result

    def _generate_audio_frames_with_actual_prefill(
        self, request_rows, *, actual_prefill_length: int, on_frame=None
    ):
        global_kv_len, _local_kv_len = self._infer_kv_lens()
        generation_defaults = self.manifest["generation_defaults"]
        row_width = int(self.manifest["tts_config"]["n_vq"]) + 1

        # ---- Prefill ----
        prefill_ids, prefill_dims = _flatten3d_int32([request_rows["inputIds"]])
        prefill_mask, prefill_mask_dims = _flatten2d_int32(request_rows["attentionMask"])
        outputs = self.sessions["prefill"].run(
            None,
            {
                "input_ids": prefill_ids.reshape(prefill_dims),
                "attention_mask": prefill_mask.reshape(prefill_mask_dims),
            },
        )
        out_names = [o.name for o in self.sessions["prefill"].get_outputs()]
        named = dict(zip(out_names, outputs, strict=True))
        global_hidden = named["global_hidden"][:, actual_prefill_length - 1, :].astype(np.float32)
        past_valid_length = int(actual_prefill_length)

        raw_past = {
            out.replace("present_", "past_"): named[out][:, :actual_prefill_length, :, :]
            for out in self.tts_meta["onnx"]["prefill_output_names"][1:]
        }
        try:
            is_static_decode = (
                self.sessions.get("decode") is not None
                and self.sessions["decode"].get_inputs()[2].shape[1] == global_kv_len
            )
        except AttributeError:
            is_static_decode = True
        past_by_name = self._pad_kv(raw_past, global_kv_len) if is_static_decode else {
            k: v.astype(np.float32) for k, v in raw_past.items()
        }

        generated_frames: list[list[int]] = []
        prev_tokens   = [[] for _ in range(int(self.manifest["tts_config"]["n_vq"]))]
        prev_tok_sets = [set() for _ in range(int(self.manifest["tts_config"]["n_vq"]))]

        for _step in range(int(generation_defaults["max_new_frames"])):
            frame: list[int] = []

            if ("local_fixed_sampled_frame" in self.sessions
                    and generation_defaults["sample_mode"] == SAMPLE_MODE_FIXED):
                should_continue, frame = self.run_local_fixed_sampled_frame(
                    global_hidden, previous_token_sets_by_channel=prev_tok_sets
                )
                if not should_continue:
                    break
                for ci, tok in enumerate(frame):
                    prev_tokens[ci].append(tok)
                    prev_tok_sets[ci].add(tok)
            else:
                local_text_logits, _ = self.run_local_decoder(global_hidden, 0, [])
                next_text = _sample_assistant_text_token(
                    local_text_logits, self.manifest, generation_defaults, self.rng
                )
                if next_text != int(self.manifest["tts_config"]["audio_assistant_slot_token_id"]):
                    break
                for ci in range(int(self.manifest["tts_config"]["n_vq"])):
                    _, audio_logits = self.run_local_decoder(global_hidden, next_text, frame)
                    ch_logits = self.slice_audio_channel_logits(audio_logits, ci).astype(np.float32)
                    tok = _sample_audio_token(
                        ch_logits, prev_tokens[ci], prev_tok_sets[ci], generation_defaults, self.rng
                    )
                    frame.append(tok)
                    prev_tokens[ci].append(tok)
                    prev_tok_sets[ci].add(tok)

            if not frame:
                break
            generated_frames.append(frame)

            next_row = np.full(
                (1, 1, row_width),
                int(self.manifest["tts_config"]["audio_pad_token_id"]),
                dtype=np.int32,
            )
            next_row[0, 0, 0] = int(self.manifest["tts_config"]["audio_assistant_slot_token_id"])
            for idx, tok in enumerate(frame):
                next_row[0, 0, idx + 1] = int(tok)

            decode_feeds = {
                "input_ids": next_row,
                "past_valid_lengths": np.asarray([past_valid_length], dtype=np.int32),
            }
            for inp in self.tts_meta["onnx"]["decode_input_names"][2:]:
                decode_feeds[inp] = past_by_name[inp]

            dec_out = self.sessions["decode"].run(None, decode_feeds)
            dec_names = [o.name for o in self.sessions["decode"].get_outputs()]
            named_dec = dict(zip(dec_names, dec_out, strict=True))
            global_hidden = _extract_last_hidden(named_dec["global_hidden"])
            past_valid_length += 1

            new_past = {
                out.replace("present_", "past_"): named_dec[out]
                for out in self.tts_meta["onnx"]["decode_output_names"][1:]
            }
            if is_static_decode:
                new_pos = past_valid_length - 1
                new_padded = {}
                for k, v in new_past.items():
                    buf = np.zeros((1, global_kv_len, 12, 64), dtype=np.float32)
                    if new_pos < global_kv_len:
                        buf[:, :new_pos, :, :] = v[:, :new_pos, :, :]
                        buf[:, new_pos, :, :] = v[:, global_kv_len, :, :]
                    else:
                        # KV 满溢：滑动窗口
                        buf[:, :global_kv_len - 1, :, :] = v[:, 1:global_kv_len, :, :]
                        buf[:, global_kv_len - 1, :, :] = v[:, global_kv_len, :, :]
                    new_padded[k] = buf
                past_by_name = new_padded
                if past_valid_length > global_kv_len:
                    past_valid_length = global_kv_len
            else:
                past_by_name = {k: v.astype(np.float32) for k, v in new_past.items()}

            if on_frame is not None:
                on_frame(generated_frames, _step, frame)

        return generated_frames
