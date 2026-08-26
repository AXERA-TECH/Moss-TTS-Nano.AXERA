# AXERA 板端 ONNX 与 axmodel 精度对比

本目录只覆盖以下 7 个可交付模型：

```text
tts_prefill
tts_decode_step
tts_local_decoder
tts_local_cached_step
tts_local_fixed_sampled_frame
codec_decode
codec_decode_step
```

`codec_encode` 是语音克隆路径才需要的模型，当前不在本轮精度对比范围内。

## 板端依赖

目标板 Python 环境需要：

```text
numpy
onnxruntime                 # 与目标板 Python/架构匹配的 CPU wheel
axengine                    # 与板端 AXERA runtime 匹配的 pyaxengine wheel
```

将整个 `quant_v2_u16` 目录（至少包括 `ptq_onnx/`、`axmodels/`、
`calibration/` 和本 `board_compare/` 目录）拷到板端。ONNX 的 `.data` 外部权重
文件必须和对应 `.onnx` 保持相对位置不变。

## 一键执行

```bash
cd quant_v2_u16/board_compare
chmod +x run_compare_all.sh
./run_compare_all.sh
```

默认使用所有模型的同一组 recorded feed `00000.npy`，每个模型的每一个输入张量都使用
该编号；因此 KV cache 不会和其他时刻的输入混用。结果会实时打印，并保存到：

```text
../reports/board_compare/onnx_axmodel_compare.json
../reports/board_compare/onnx_axmodel_compare.csv
```

可选用法：

```bash
# 同时验证 0、1、5 号 feed
SAMPLE_INDEX=0,1,5 ./run_compare_all.sh

# 全部可用 recorded feed（耗时会明显增加）
./run_compare_all.sh --all-samples

# 单独定位某一个模型
./run_compare_all.sh --model codec_decode_step

# 设定判定阈值；任一输出 cosine 低于阈值，脚本返回非零
MIN_COSINE=0.995 ./run_compare_all.sh
```

报告同时列出 `cosine`、`max_abs_error`、`MSE` 和整数输出的 exact-match rate。
最终的通过/失败判定以各输出的 cosine 阈值为准。`tts_prefill` 使用的是
`patched_moss_tts_prefill_finite_mask.onnx`；`codec_decode_step` 使用的是
`patched_moss_audio_tokenizer_decode_step_no_scatternd.onnx`。两者都必须与本次
量化生成的 axmodel 对齐。
