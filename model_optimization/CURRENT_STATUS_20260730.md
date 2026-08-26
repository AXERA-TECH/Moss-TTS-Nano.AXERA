# MOSS-TTS-Nano AX650 optimization status (2026-07-30)

## Accepted quality baseline

The current default quality path is:

```text
tts_prefill.axmodel
-> tts_local_fixed_sampled_frame.axmodel
-> ../MOSS-TTS-Nano.AXERA/models/onnxmodels/tts_decode_step.onnx
-> codec_decode.axmodel
```

The decode ONNX SHA256 is:

```text
7ea885af519913fb9a79b99523b9a9ed7bc4c1d9673077d6124e00edbad15a65
```

The accepted eight-sentence batch is:

```text
outputs/decode_onnx_batch/20260730_151534
```

All eight requests stopped naturally. It generated 467 frames / 37.360 seconds of speech.

## ONNX Runtime thread sweep

Result:

```text
outputs/decode_onnx_thread_sweep/20260730_163941
```

All thread settings produced byte-identical tokens and WAV files. ORT default threading is fastest:

| Intra-op threads | Decode ms/frame | Generation RTF | Total RTF |
|---:|---:|---:|---:|
| 0 | 76.835 | 1.1521 | 1.2811 |
| 2 | 165.970 | 2.2654 | 2.3942 |
| 4 | 99.640 | 1.4364 | 1.5652 |
| 6 | 80.096 | 1.1920 | 1.3210 |
| 8 | 77.332 | 1.1580 | 1.2867 |

Keep `--decode-onnx-threads 0` as the default.

## Dynamic-KV ONNX candidate

Candidate:

```text
../MOSS-TTS-Nano/models/onnxsim-dynamic-tts/moss_tts_decode_step.onnx
SHA256 508eec853c6ac4b5019c5aa815ebcfe7fbf587fc49e5ffa108b5a6562a82872d
```

Board result:

```text
outputs/decode_onnx_batch/20260730_162747
```

The first request includes a large lazy-initialization cost (`RTF=4.3112`). Excluding that first
request, the remaining seven requests have a weighted per-request RTF of `1.1634`, versus `1.2697`
for the warmed static ONNX path. Dynamic KV therefore has a real steady-state performance benefit,
but a much larger startup cost:

```text
dynamic model load: 136.709s
static model load:    8.931s
```

Dynamic and static decode are not bit-exact. All eight autoregressive token streams diverged and
the generated frame count changed from 467 to 455. This does not by itself prove poor perceptual
quality, but it means dynamic decode is not a lossless replacement and must pass listening tests.

## Rejected candidates

- `tts_decode_step.axmodel`: fast when unused KV is cleared, but long text can end early or produce
  tail noise.
- new-KV-only ONNX: byte-identical quality, but decode slowed from about 77.5 to 122.6 ms/frame.
- fixed `assistant_random_u=0.5`: diagnostic only; it must not be used as a production workaround
  for premature stopping.

## Short-sentence target

The next independent profile is intended for one sentence of roughly 10-20 Chinese characters:

```text
prefill_seq=256
dynamic-KV decode ONNX on CPU
max_new_frames=128 initially
existing validated local-fixed sampler and codec AXModels
```

For the Junhao voice, prompt/template overhead is 175 rows, leaving 81 text tokens in a 256-row
prefill model. Longer input will be split at punctuation before request generation. Voices with a
larger built-in reference prompt may not fit this profile and must be checked separately.

## Short profile implementation result

The independent profile is packaged under `models/short_dynamic` and does not replace defaults.

```text
prefill ONNX valid-prefix cosine:   0.9999999999999998
dynamic decode re-export cosine:    0.9999999999999998
prefill quant global_hidden cosine: 0.99989
prefill check0 max_cycle:           19,071,502
512 prefill max_cycle:              54,569,106
```

The onnxsim full chain generated three valid WAV files before quantization:

```text
../Moss-TTS-Nano.AXERA/model_convert/quant_short_dynamic/reports/onnxsim_wav/
```

Board test command:

```bash
bash run_board_short_dynamic_batch_test.sh
```

## Static320 ORT INT8 candidate

The host-quantized static decode profile is packaged independently under:

```text
models/short_static320
```

The decode model uses fixed `KV=320` and returns only one new KV row per layer.
Only the 48 constant-weight Linear MatMul nodes are quantized. Attention QK/AV,
LayerNorm, Softmax, RoPE, masks, and KV inputs/outputs remain FP32.

Host validation results:

```text
static320 FP32 vs dynamic FP32 minimum cosine: 0.999999999999
static320 FP32 maximum absolute error:         5.36e-6
INT8 global_hidden minimum cosine:             0.994353
INT8 all-output minimum cosine:                0.991322
FP32 decode size:                              420.7 MiB
INT8 decode size:                              178.0 MiB
host single-step speedup:                      1.52x QDQ / 1.70x QOperator
```

The 8-sentence host full-chain test generated identical frame counts, stop
positions, codec tokens, and WAV files for FP32, INT8 QDQ, and INT8 QOperator.

C++ now reads static KV capacity from the ONNX input shape. The board profile
enforces:

```text
actual_len + max_new_frames <= 320
```

Board A/B command:

```bash
bash run_board_short_static320_ab_test.sh
```

The script runs FP32, INT8 QDQ, and INT8 QOperator with the same requests,
prints every sentence RTF, reports the steady mean excluding the first sample,
and records token/WAV hashes. Board listening and RTF acceptance are pending.

First board result:

```text
outputs/short_static320_ab/20260730_190402
```

Static shape did not remove cold-start execution cost. FP32 sentence RTF began
at `6.4738, 2.8853` before settling near `1.19-1.50`; INT8 QDQ began at
`4.8543, 2.1821` before settling near `1.01-1.30`. This matches lazy ORT weight
prepacking/page faults and CPU frequency ramp-up, not dynamic-shape planning.

QDQ was faster than QOperator on the board. QDQ and QOperator produced
byte-identical tokens/WAVs, but both differed from FP32, so host-only token
equivalence is insufficient after the AXModel prefill/local stages are inserted.

The C++ runner now supports `--decode-warmup-frames` and resets all timing/KV
state before formal inference. The static320 board script defaults to 32 warmup
frames and prints per-sentence decode ms/frame. Recommended next run:

```bash
VARIANTS="int8_qdq" DECODE_WARMUP_FRAMES=32 \
  bash run_board_short_static320_ab_test.sh
```
