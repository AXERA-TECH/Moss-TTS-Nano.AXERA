# Decode dynamic-KV ONNX

## Candidate

```text
../MOSS-TTS-Nano/models/onnxsim-dynamic-tts/moss_tts_decode_step.onnx
../MOSS-TTS-Nano/models/onnxsim-dynamic-tts/moss_tts_decode_step.data
```

The candidate uses the same model weights but accepts `[1, past_seq, 12, 64]` KV inputs and returns
`past_seq + 1` rows. The C++ runtime copies only the valid prefill prefix from NPU and grows the host
KV cache one row per generated frame.

## Local validation

ONNX Runtime 1.23.1, 4 intra-op threads, deterministic random inputs:

| past_seq | static ms | dynamic onnxsim ms | global-hidden cosine | max abs |
|---:|---:|---:|---:|---:|
| 196 | 14.58 | 12.81 | 1.0 | 4.59e-6 |
| 256 | 14.51 | 11.37 | 1.0 | 4.65e-6 |
| 320 | 16.30 | 14.54 | 1.0 | 6.39e-6 |

The candidate is not bit-exact, so board-side autoregressive token and WAV comparison is mandatory.
