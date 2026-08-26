# MOSS-TTS Nano AX650 重量化（v2）

这个目录是独立的重量化工作区；不会修改 `model_convert/` 现有配置，也不会覆盖
Hugging Face 下载目录 `MOSS-TTS-Nano.AXERA/models/axmodels/` 的产物。

目标是先获得无 FP32 默认子图的 U16 基线，并把卷积 bias 改为 S32；LayerNorm 的小型
scale 常量保持 FP32（实测这是固定帧模型从 0.74319 恢复到 1.0 cosine 的必要条件）。
随后只根据 `precision_analysis_table.txt` 对首个误差点做最小范围的混合精度回退。

目录约定：

```text
quant_v2_u16/
├── onnx_export/        # 新导出的静态 ONNX；不复用旧实验的 ONNX
├── ptq_onnx/           # 仅为 Pulsar2 兼容性 patch 的 ONNX 副本
├── calibration/        # 由 onnx_export 静态运行时记录的输入样本
├── configs/            # 自动生成的纯 U16/S32 Pulsar2 配置
├── builds/              # 每个模型独立的 Pulsar2 build、quant ONNX 和日志
├── axmodels/            # 只放通过验收的候选 axmodel
└── reports/             # ONNX patch 对齐、量化精度和构建汇总
```

## 固定环境

导出、静态 ONNX 验证和校准数据生成：`moss-quant`。

```bash
bash export_static_onnx.sh
bash generate_calibration.sh
python compare_onnx_variants.py
```

量化：`base`，并激活 Pulsar2。

```bash
source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate base
source /data/huyuan/npu-codebase/script/npu_dev
bash build_one.sh tts_local_fixed_sampled_frame 0
```

`build_one.sh <model> 0` 是快速的 PTQ/precision-analysis 基线。确认
`reports/quant_summary.json` 中输出 cosine 达标后，再用 `3` 进行 NPU backend cosine
检查，例如：

```bash
bash build_one.sh codec_encode 3
```

不要同时构建多个大模型；每个 build 目录会保留 `precision_analysis_table.txt` 和
`build_context.json`，供下一轮最小化混合精度调优。

## 量化策略

- 默认所有可量化子图为 `U16`，没有 `DEFAULT -> FP32` 规则。
- `conv_bias_data_type=S32`；`ln_scale_data_type=FP32` 只保留 LayerNorm scale 常量精度，
  不会形成 FP32 LayerNorm 或 FP32 默认子图。
- 保留 SmoothQuant，并允许 Pulsar2 自动 refine scale；校准集来自同一套静态 ONNX。
- 每个输入最多取 24 个样本；KV-cache / streaming codec 子模型最多取 32 个样本，避免
  全量缓存样本使量化时间和内存不可控。
- 原始静态运行时会记录 `audio_random_u`；PTQ 的 `patch_08` 将其固定为 argmax
  常量，因此最终 PTQ ONNX 的实际接口为 3 个输入，配置始终以该实际接口为准。
- 只有在首个低 cosine 张量已定位后，才在 `configs/tuned/` 增加单层或极小子图的 FP32。

## 逐模型板端对比

每个模型的输入名称、静态 shape、校准目录和 axmodel 名称记录在
`model_manifest.json`。板端逐模型比对可直接使用：

```text
calibration/<calibration_group>/<input_name>/00000.npy
```

同一个模型目录下所有输入的 `00000.npy` 是同一次 recorded feed，适合分别喂给
ONNX Runtime 和 axengine。不要混用不同序号的输入；KV cache 模型尤其如此。

量化完成后，`python summarize_build.py` 会把各 build 的最终 cosine、首个低精度张量、
estimated cycles、axmodel 路径汇总到 `reports/quant_summary.{json,md}`。

## 板端全链路 ONNX / axmodel 对比

逐模型精度通过后，完整链路采用“本机 ONNX 参考 + 板端 axmodel”两阶段对比，避免板端 CPU
执行 ONNX：

```bash
# 本机（moss-quant）生成 reference bundle
cd model_convert/quant_v2_u16/full_chain_compare
./run_onnx_reference.sh

# 将 reference bundle 拷到板端后，板端只执行 axmodel
REFERENCE_DIR=/path/to/full_chain_reference/<timestamp> ./run_axmodel_board.sh
```

默认路径为 `tts_prefill -> tts_local_fixed_sampled_frame -> tts_decode_step -> codec_decode`。
本机参考包保存 ONNX wav、浮点 waveform、token、共享 prompt codes 和请求配置；板端结果保存
axmodel wav/token、总耗时/逐模型耗时、音频 cosine 的 JSON 报告。详细依赖和扩展用法见
`full_chain_compare/README.md`。
