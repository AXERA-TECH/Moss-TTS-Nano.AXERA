# MOSS-TTS-Nano.AXERA

AX650 适配工程，包含模型导出、ONNX 验证、校准数据生成、Pulsar2 量化，以及 Python/C++
板端推理源码。量化模型和编译后的 AX650 程序不放在 GitHub，请从配套 Hugging Face
仓库下载：

<https://huggingface.co/AXERA-TECH/MOSS-TTS-Nano.AXERA>

## 快速使用

如果只需要在 AX650 板端运行，请直接使用 Hugging Face 仓库。推荐链路是：

```text
tts_prefill.axmodel
→ tts_local_fixed_sampled_frame.axmodel
→ static320 FP32 decode ONNX（CPU）
→ codec_decode.axmodel
```

该链路在多句测试中 Token/WAV 与原始 512-KV FP32 路径完全一致，板端稳态 RTF 约
`1.10–1.13`。Hugging Face 仓库中的 `run_ax650.sh` 已配置好默认模型和参数。

## 源码目录

```text
model_convert/       导出、ONNX 对比、校准和 Pulsar2 配置
python/              Python/axengine 推理源码
cpp/                 AX650 C++ 推理源码和交叉编译脚本
tools/               ONNX 优化与验证工具
configs/             tokenizer 和模型元数据
models/README.md     原始 checkpoint 和发布模型说明
```

## 环境安装

ONNX 导出、验证和校准数据生成使用 `moss-quant`：

```bash
conda activate moss-quant
pip install -r requirements.txt
```

Pulsar2 量化使用 base 环境：

```bash
conda activate base
source /data/huyuan/npu-codebase/script/npu_dev
```

本机验证过的 AX650 交叉编译工具链：

```text
GCC: /data/shared/huyuan/toolchains/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu
BSP: /data/shared/huyuan/toolchains/ax650n_bsp_sdk/msp/out
```

工具链不上传；`cpp/download_toolchains.sh` 记录了下载和环境变量配置方式。

## 模型导出和量化

先按 [models/README.md](models/README.md) 放置原始 checkpoint，再执行：

```bash
bash 01_export_static_onnx.sh
bash 02_infer_onnx.sh
bash 03_generate_calib.sh
bash 04_quant.sh
```

完整的实验记录和分模型配置位于 `model_convert/quant_v2_u16/README.md`。最终生成的
`.axmodel`、`.onnx` 和 `.data` 应放到 Hugging Face 发布目录，不要提交到 GitHub。

## C++ 编译

源码编译需要 AArch64 ONNX Runtime、GCC 和 AX650 BSP：

```bash
TOOLCHAIN_ROOT=/data/shared/huyuan/toolchains/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu \
BSP_MSP_DIR=/data/shared/huyuan/toolchains/ax650n_bsp_sdk/msp/out \
ONNXRUNTIME_DIR=/path/to/onnxruntime-aarch64 \
bash cpp/build_ax650.sh
```

编译产物默认位于 `cpp/bin/`，该目录被 `.gitignore` 排除。发布时将 AX650 可执行文件和
ONNX Runtime 运行库放入 Hugging Face 的 `bin/moss_tts_ax650/`。

## 许可证

本仓库只整理 AXERA 适配代码；原始模型、tokenizer 和上游工程的许可证条款仍然适用。
