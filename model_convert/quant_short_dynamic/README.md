# Short-sentence dynamic-decode profile

This is an independent AX650 export and quantization workspace. It does not overwrite
`quant_v2_u16` or the packaged runtime models.

## Target chain

```text
short tts_prefill.axmodel (prefill_seq=256)
-> existing validated tts_local_fixed_sampled_frame.axmodel
-> dynamic-KV tts_decode_step.onnx on CPU
-> existing validated codec_decode.axmodel (128 frames)
```

The first iteration changes only prefill sequence length. Decode stays FP32 ONNX, while local
sampling and codec remain the accepted AXModels. A 96-frame codec profile may be evaluated only
after this chain passes board quality tests.

For Junhao, the fixed prompt/template occupies 175 rows. `prefill_seq=256` therefore leaves 81 text
tokens, which covers the intended 10-20 Chinese-character sentence profile with margin.

## Artifact layout

```text
quant_short_dynamic/
├── onnx_export/tts_short_256/
├── onnxsim/tts_short_256/
├── calibration/prefill/
├── configs/
├── builds/
├── axmodels/
├── reports/
└── .work_tmp/
```

All temporary files and caches must remain under `.work_tmp`.

## Workflow

```bash
bash export_short_dynamic.sh
bash prepare_short_quant.sh
bash build_prefill.sh 0
bash build_prefill.sh 3
```

`export_short_dynamic.sh` and `prepare_short_quant.sh` activate `moss-quant`. `build_prefill.sh`
activates `base` and then sources the Pulsar2 NPU environment.

Acceptance requires onnxsim success, WAV generation through the full simplified ONNX chain, ONNX
parity for valid prompt rows, Pulsar2 precision analysis, backend check, and the board-side
autoregressive quality batch. The new axmodel must not replace the packaged baseline until the full
chain passes.

## Current result

The post-onnxsim full ONNX chain generated three WAV files successfully. Valid prompt rows match the
accepted 512 prefill with minimum cosine `0.9999999999999998`. Pulsar2 check0 completed with:

```text
global_hidden cosine: 0.99989
max_cycle:            19,071,502
axmodel SHA256:       0966290b13ed84083bcc68439547ab456caa9c69bf07b952de12f44c70328206
```

The first check0 attempt failed on `/rotary_emb/Einsum`; `patch_short_prefill.py` replaces
`Einsum(bs,d->bsd)` with `Unsqueeze + Unsqueeze + Mul`. ONNX parity and WAV generation were rerun
after the patch before the successful build.
