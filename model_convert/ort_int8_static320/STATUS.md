# Status

## Scope

- Quantization target: ONNX Runtime CPU decode model
- Quantization location: development host in `moss-quant`
- Pulsar2: not used for decode INT8
- Fixed KV capacity: 320 rows
- Prefill: existing 256-row AXModel
- Local sampler: existing validated AXModel
- Codec: existing 128-frame AXModel

## Required validation gates

1. Static FP32 versus validated dynamic FP32 cosine >= 0.99.
2. Static FP32 full-chain WAV generation succeeds.
3. Calibration feeds come from real autoregressive short-sentence runs.
4. INT8 single-step outputs and full-chain tokens/WAV are compared with FP32.
5. Board A/B reports model load, first-sentence RTF, steady RTF, and decode ms/frame.

## Current state

- Static320 full-cache and new-row FP32 models generated with onnxsim.
- Fixed-current-row attention mask rewritten in all 12 transformer layers.
- FP32 alignment passed over 8 autoregressive steps:
  minimum cosine `0.999999999999`, maximum absolute error `5.36e-6`.
- FP32 full-cache and new-row full-chain WAV/token outputs are byte-identical.
- Real calibration set contains 44 feeds from 8 short sentences and covers
  `past_valid_length=187..261`.
- QDQ and QOperator INT8 candidates quantize 48 constant-weight Linear MatMul
  nodes with U8 activations and per-channel symmetric S8 weights.
- INT8 minimum `global_hidden` cosine is `0.994353`; minimum cosine over all
  outputs is `0.991322`.
- Both INT8 candidates generated identical codec tokens and stop positions to
  FP32 for all 8 host full-chain WAV tests.
- C++ runtime now infers static KV capacity from ONNX input shape and supports
  static320 new-row I/O binding.
- Board package is under `MOSS-TTS-Nano.AXERA.Optimized/models/short_static320`.
- Board RTF and listening test are pending.
