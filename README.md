# Moss-TTS-Nano.AXERA

MOSS-TTS-Nano 的 AX650 适配工程，包含：

1. 静态 ONNX 导出和验证；
2. 量化校准数据生成；
3. Pulsar2 量化；
4. Python/C++ 板端推理。

量化模型和编译好的 AX650 程序位于 Hugging Face：

<https://huggingface.co/AXERA-TECH/MOSS-TTS-Nano.AXERA>

## 原始模型

导出前下载并放置：

```text
models/MOSS-TTS-Nano-100M/
models/MOSS-Audio-Tokenizer-Nano/
```

下载地址：

```text
https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M
https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano
```

## 目录结构

```text
Moss-TTS-Nano.AXERA/
├── 01_export_static_onnx.sh    导出静态 ONNX
├── 02_infer_onnx.sh             ONNX 推理验证
├── 03_generate_calib.sh         生成校准数据
├── 04_quant.sh                   Pulsar2 量化
├── model_convert/                导出、校准和量化脚本
├── python/                       Python 推理源码
├── cpp/                          C++ 推理源码和编译脚本
├── configs/                      tokenizer 和推理元数据
└── models/README.md              模型下载说明
```

## 环境

先创建用于 ONNX 导出、验证和校准数据生成的 Python 环境：

```bash
conda create -n moss-quant python=3.10 -y
conda activate moss-quant
pip install -r requirements.txt
```

导出、验证和校准数据生成均在 `moss-quant` 环境中执行。执行 Pulsar2
量化时，请使用已安装 Pulsar2 的量化环境，并确保命令 `pulsar2` 可用；具体环境
激活方式由客户自己的 Pulsar2 安装决定，工程不绑定某个绝对路径。

如需编译 C++ 板端程序，请先准备 AX650 BSP、AArch64 GCC 和 AArch64 ONNX
Runtime。GCC 和 BSP 可直接下载：

```bash
bash cpp/download_toolchains.sh
```

脚本默认安装到 `$HOME/axera-toolchains`，也可通过 `TOOLCHAIN_DIR` 指定其他目录。

## 1. 导出静态 ONNX

```bash
bash 01_export_static_onnx.sh
```

主要输出位于 `model_convert/onnx/`。导出脚本会执行静态化、图补丁和 ONNX 准备。

## 2. ONNX 推理验证

```bash
bash 02_infer_onnx.sh
```

常用参数：

```bash
TEXT="你好，今天是美好的一天。" \
VOICE=Junhao \
MAX_NEW_FRAMES=128 \
bash 02_infer_onnx.sh
```

## 3. 生成量化校准数据

```bash
bash 03_generate_calib.sh
```

默认输出：`model_convert/calib_data_static_onnxsim/`。

## 4. Pulsar2 量化

```bash
bash 04_quant.sh
```

最终 AXModel 输出到 `model_convert/axmodels/`。量化配置和精度分析脚本位于
`model_convert/`，主机 CPU decode 优化脚本位于 `model_convert/ort_int8_static320/`。

导出的 `.axmodel`、`.onnx` 和 `.data` 不提交到 GitHub，发布模型请使用配套 Hugging Face
仓库。

## 5. Python 板端推理

量化模型请先从 Hugging Face 下载。使用源码目录中的 Python 入口：

```bash
bash run_python.sh \
  --text "你好，今天是美好的一天。" \
  --voice Junhao \
  --decode-backend onnx \
  --output-wav outputs/python.wav
```

默认链路为：

```text
prefill.axmodel → local_fixed_sampled_frame.axmodel
→ static320 FP32 decode ONNX → codec_decode.axmodel
```

## 6. C++ 编译和板端推理

准备好工具链后，使用客户本机的路径编译：

```bash
TOOLCHAIN_ROOT="$HOME/axera-toolchains/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu" \
BSP_MSP_DIR="$HOME/axera-toolchains/ax650n_bsp_sdk/msp/out" \
ONNXRUNTIME_DIR=/path/to/onnxruntime-aarch64 \
bash cpp/build_ax650.sh
```

板端运行（模型目录默认指向配套 Hugging Face 目录）：

```bash
bash run_cpp.sh \
  --text "你好，今天是美好的一天。" \
  --voice Junhao \
  --decode-backend onnx \
  --output-wav outputs/cpp.wav
```

默认 static320 FP32 路径在多句测试中与原始 512-KV FP32 路径 Token/WAV 一致，板端稳态
RTF 约 `1.10–1.13`。static320 要求 `实际 prefill 长度 + max_new_frames <= 320`，长文本
请按标点分段。

## 许可证

原始模型、tokenizer 和上游工程的许可证条款仍然适用。本仓库只整理 AXERA 适配代码。
