#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import onnx


WORK_DIR = Path(__file__).resolve().parent
EXPORT_DIR = WORK_DIR / "onnxsim" / "tts_short_256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def interface(path: Path) -> dict[str, list[dict[str, object]]]:
    model = onnx.load_model(str(path), load_external_data=False)

    def values(items: object) -> list[dict[str, object]]:
        result: list[dict[str, object]] = []
        for item in items:
            dims: list[int | str] = []
            for dim in item.type.tensor_type.shape.dim:
                if dim.HasField("dim_value"):
                    dims.append(int(dim.dim_value))
                else:
                    dims.append(str(dim.dim_param or "?"))
            result.append({"name": item.name, "shape": dims})
        return result

    return {"inputs": values(model.graph.input), "outputs": values(model.graph.output)}


def main() -> None:
    prefill = EXPORT_DIR / "moss_tts_prefill.onnx"
    decode = EXPORT_DIR / "moss_tts_decode_step.onnx"
    paths = [prefill, decode, EXPORT_DIR / "moss_tts_prefill.data", EXPORT_DIR / "moss_tts_decode_step.data"]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    payload = {
        "profile": "short_dynamic_256",
        "prefill_seq": 256,
        "intended_text": "one sentence, approximately 10-20 Chinese characters",
        "voice": "Junhao",
        "junhao_fixed_prompt_rows": 175,
        "junhao_text_token_capacity": 81,
        "decode_backend": "onnx_dynamic_kv_cpu",
        "codec_frames": 128,
        "models": {
            "prefill_ptq_onnx": {
                "path": str(prefill),
                "sha256": sha256(prefill),
                "interface": interface(prefill),
            },
            "decode_dynamic_onnx": {
                "path": str(decode),
                "sha256": sha256(decode),
                "interface": interface(decode),
            },
            "prefill_external_data": {
                "path": str(EXPORT_DIR / "moss_tts_prefill.data"),
                "sha256": sha256(EXPORT_DIR / "moss_tts_prefill.data"),
            },
            "decode_external_data": {
                "path": str(EXPORT_DIR / "moss_tts_decode_step.data"),
                "sha256": sha256(EXPORT_DIR / "moss_tts_decode_step.data"),
            },
        },
    }
    output = WORK_DIR / "reports" / "profile_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
