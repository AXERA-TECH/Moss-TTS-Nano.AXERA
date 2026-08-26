"""Runtime adapters for static decode models that return only new KV rows."""
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np


WORK_DIR = Path(__file__).resolve().parent
CONVERT_ROOT = WORK_DIR.parents[1]
sys.path.insert(0, str(CONVERT_ROOT))
sys.path.insert(0, str(CONVERT_ROOT / "python"))

from axera_tts_runtime_full8 import Full8StaticOnnxTtsRuntime  # noqa: E402


DecodeFeedCallback = Callable[[Mapping[str, np.ndarray]], None]


class NewKvSessionAdapter:
    """Present new-row decoder outputs as full-cache outputs to the reference runtime."""

    def __init__(self, session, on_feed: DecodeFeedCallback | None = None) -> None:
        self.session = session
        self.on_feed = on_feed
        self.input_names = [item.name for item in session.get_inputs()]
        self.output_names = [item.name for item in session.get_outputs()]
        if len(self.input_names) != 26 or len(self.output_names) != 25:
            raise ValueError("unexpected decode session interface")

    def get_inputs(self):
        return self.session.get_inputs()

    def get_outputs(self):
        return self.session.get_outputs()

    def run(self, output_names, input_feed, *args, **kwargs):
        if self.on_feed is not None:
            self.on_feed(input_feed)
        outputs = self.session.run(output_names, input_feed, *args, **kwargs)
        expanded = [outputs[0]]
        for index, new_row in enumerate(outputs[1:]):
            past_name = self.input_names[index + 2]
            past = np.asarray(input_feed[past_name], dtype=np.float32)
            row = np.asarray(new_row, dtype=np.float32)
            if row.shape[1] != 1:
                raise ValueError(f"expected one new KV row, got {row.shape}")
            expanded.append(np.concatenate([past, row], axis=1))
        return expanded


class RecordingSessionAdapter:
    """Record decoder feeds while preserving a full-cache session interface."""

    def __init__(self, session, on_feed: DecodeFeedCallback | None = None) -> None:
        self.session = session
        self.on_feed = on_feed

    def get_inputs(self):
        return self.session.get_inputs()

    def get_outputs(self):
        return self.session.get_outputs()

    def run(self, output_names, input_feed, *args, **kwargs):
        if self.on_feed is not None:
            self.on_feed(input_feed)
        return self.session.run(output_names, input_feed, *args, **kwargs)


class Static320OnnxTtsRuntime(Full8StaticOnnxTtsRuntime):
    def __init__(self, *args, on_decode_feed: DecodeFeedCallback | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        decode = self.sessions["decode"]
        kv_input_shape = decode.get_inputs()[2].shape
        kv_output_shape = decode.get_outputs()[1].shape
        if int(kv_input_shape[1]) != 320:
            raise ValueError(f"expected static KV=320, got {kv_input_shape}")
        if int(kv_output_shape[1]) == 1:
            self.sessions["decode"] = NewKvSessionAdapter(decode, on_decode_feed)
        elif int(kv_output_shape[1]) == 321:
            self.sessions["decode"] = RecordingSessionAdapter(decode, on_decode_feed)
        else:
            raise ValueError(f"unexpected static decode output shape: {kv_output_shape}")

    def _infer_kv_lens(self) -> tuple[int, int]:
        # local_cached_step remains dynamic in the short package, but fixed
        # sampling uses local_fixed_sampled_frame and does not consume its KV.
        return 320, 24

    def _generate_audio_frames_with_actual_prefill(
        self, request_rows, *, actual_prefill_length: int, on_frame=None
    ):
        max_new_frames = int(self.manifest["generation_defaults"]["max_new_frames"])
        if actual_prefill_length + max_new_frames > 320:
            raise ValueError(
                "static320 capacity exceeded: "
                f"actual_prefill_length={actual_prefill_length} + "
                f"max_new_frames={max_new_frames} > 320"
            )
        return super()._generate_audio_frames_with_actual_prefill(
            request_rows,
            actual_prefill_length=actual_prefill_length,
            on_frame=on_frame,
        )
