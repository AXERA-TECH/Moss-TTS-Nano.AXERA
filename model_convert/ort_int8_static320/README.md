# ORT INT8 static320 decode

This work directory builds and validates a host-quantized ONNX Runtime CPU
decode model. It does not use Pulsar2 and does not produce a decode AXModel.

Target chain:

```text
prefill_seq=256 AXModel
-> static KV=320 ONNX decode (FP32 or INT8, ORT CPU)
-> validated local_fixed AXModel
-> codec_decode 128-frame AXModel
```

Fixed capacity rule:

```text
actual_prefill_length + max_new_frames <= 320
```

Environment:

```bash
source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate moss-quant
export WORK_TMP=$PWD/.work_tmp
export TMPDIR=$WORK_TMP/tmp
export MPLCONFIGDIR=$WORK_TMP/matplotlib
export XDG_CACHE_HOME=$WORK_TMP/xdg_cache
```

Build the FP32 baselines:

```bash
python build_static_decode.py
```

Validate FP32 alignment and full-chain WAV output:

```bash
python validate_fp32.py
python validate_fp32_wav.py
```

Collect real autoregressive feeds, quantize, and validate INT8:

```bash
python collect_calibration.py
python quantize_decode.py
python validate_int8_steps.py
python validate_int8_wav.py
```

Package the board profile:

```bash
bash package_board.sh
```

Outputs:

```text
onnx/fp32_full/   static [1,320,12,64] KV input and full [1,321,12,64] KV output
onnx/fp32_newkv/  same computation, but only [1,1,12,64] new KV rows are outputs
```

The full-cache model is retained for reference alignment. The new-row model is
the production candidate because it avoids returning 24 full KV tensors on
every autoregressive step.

Validated results:

```text
FP32 static vs dynamic minimum cosine: 0.999999999999
INT8 global_hidden minimum cosine:      0.994353
INT8 all-output minimum cosine:         0.991322
FP32 size:                              420.7 MiB
INT8 QDQ/QOperator size:                178.0 MiB
8-sentence codec tokens:                identical for FP32/QDQ/QOperator
```
