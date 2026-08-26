# Decode new-KV-only ONNX

## Source

```text
../MOSS-TTS-Nano.AXERA/models/onnxmodels/tts_decode_step.onnx
sha256 7ea885af519913fb9a79b99523b9a9ed7bc4c1d9673077d6124e00edbad15a65
```

## Optimized model

```text
models/onnxmodels/tts_decode_step_newkv.onnx
models/onnxmodels/tts_decode_step_newkv.data
sha256 7204be2e4f0e95012947d6012674a83f01d34877f3d4a1f1b829b81178cd2d1c (onnx)
sha256 6987f34ddfc8fa895889d01bab457f215cc45f649ddbdd8dadf01beace7a7f92 (data)
```

The transformer and attention graph are unchanged. The 24 external present-KV outputs are changed
from `[1, 513, 12, 64]` to the newly generated `[1, 1, 12, 64]` row. Full present-KV tensors remain
internal because attention consumes them in the same decode step.

## Validation

Environment: `moss-quant`, ONNX Runtime 1.23.1, 4 intra-op threads.

```bash
python tools/validate_decode_newkv.py \
  --reference ../MOSS-TTS-Nano.AXERA/models/onnxmodels/tts_decode_step.onnx \
  --optimized models/onnxmodels/tts_decode_step_newkv.onnx \
  --output model_optimization/decode_newkv/validation.json \
  --threads 4 \
  --runs 8
```

All 25 outputs match exactly after comparing each optimized KV row with row 512 of the reference
present-KV output. `global_hidden` also matches exactly. The x86 benchmark improved from 16.62 ms to
16.28 ms per step (1.02x). Preallocated ONNX Runtime I/O Binding reduced a separate 20-run x86
benchmark from 19.24 ms to 16.15 ms (1.19x). The C++ wrapper enables I/O Binding only when it detects
new-row KV outputs. Board-side acceptance is required before making this model the default.
