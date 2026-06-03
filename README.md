# Moss-TTS-Nano.AXERA

MOSS-TTS-Nano 静态 ONNX 导出、ONNX 推理验证、校准数据生成和 Pulsar2 量化demo。

## 原始模型

导出前请先下载原始 PyTorch checkpoint，并放到当前工程的 `models/` 目录：

模型下载地址：

```text
https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M
https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano
```

下载到：
```text
models/MOSS-TTS-Nano-100M/
models/MOSS-Audio-Tokenizer-Nano/
```

## 目录结构

```text
Moss-TTS-Nano.AXERA/
├── 01_export_static_onnx.sh
├── 02_infer_onnx.sh
├── 03_generate_calib.sh
├── 04_quant.sh
├── assets/audio/zh_1.wav
├── configs/
├── model_convert/
│   ├── exporters/
│   ├── patches/
│   ├── config_*.json
│   ├── build_full8_ptq.sh
│   ├── calibration.py
│   ├── export_full8_static_onnx.py
│   ├── patch_static_kv_mask.py
│   └── prepare_onnx.py
├── models/
├── moss_tts_nano/
├── python/
├── requirements.txt
└── README.md
```

## 环境

ONNX 导出、ONNX Runtime 推理和校准数据生成使用 `moss-quant` 环境：

```bash
conda create -n moss-quant python==3.12
conda activate moss-quant
pip install -r requirements.txt
```

## 1. 导出静态 ONNX

```bash
bash 01_export_static_onnx.sh
```

主要输出：

```text
model_convert/onnx/
configs_infer_static/
```

## 2. ONNX 推理验证

```bash
bash 02_infer_onnx.sh
```

默认参数：

```text
TEXT=你好，今天是美好的一天。
VOICE=Junhao  
SEED=1234
MAX_NEW_FRAMES=128
OUTPUT=outputs/onnx_static_reexport.wav
```
VOICE 可选：
## 内置音色（18种）

| 名称 | 描述 | 类型 |
|------|------|------|
| Junhao | CN 欢迎关注模思智能 | 🇨🇳 Chinese Male |
| Zhiming | CN 京味胡同闲聊 | 🇨🇳 Chinese Male |
| Weiguo | CN 说书 | 🇨🇳 Chinese Male |
| Xiaoyu | CN 明星 | 🇨🇳 Chinese Female |
| Yuewen | CN 机车 | 🇨🇳 Chinese Female |
| Lingyu | CN 深夜电台 | 🇨🇳 Chinese Female |
| Trump | EN Trump | 🇬🇧 English Male |
| Ava | EN The Bitter Lesson | 🇬🇧 English Female |
| Bella | EN A Gentle Reminder | 🇬🇧 English Female |
| Adam | EN English News | 🇬🇧 English Male |
| Nathan | EN The Quiet Motion of the World | 🇬🇧 English Male |
| Soyo | JP Soyo | 🇯🇵 Japanese Female |
| Saki | JP Saki | 🇯🇵 Japanese Female |
| Mortis | JP Mortis | 🇯🇵 Japanese Female |
| Umiri | JP Umiri | 🇯🇵 Japanese Female |
| Mei | JP Togawa | 🇯🇵 Japanese Female |
| Anon | JP Anon | 🇯🇵 Japanese Female |
| Arisa | JP Arisa | 🇯🇵 Japanese Female |

## 3. 生成量化校准数据

```bash
bash 03_generate_calib.sh
```

默认输出：

```text
model_convert/calib_data_static_onnxsim/
```

## 4. Pulsar2 量化

先激活 Pulsar2 环境(本地验证的量化环境pulsar2.5.1)

```bash
bash 04_quant.sh
```

量化完成后，最终 axmodel 会复制到：

```text
model_convert/axmodels/
```

最终输出：

```text
model_convert/axmodels/tts_prefill.axmodel
model_convert/axmodels/tts_local_decoder.axmodel
model_convert/axmodels/tts_local_fixed_sampled_frame.axmodel
model_convert/axmodels/tts_decode_step.axmodel
model_convert/axmodels/tts_local_cached_step.axmodel
model_convert/axmodels/codec_encode.axmodel
model_convert/axmodels/codec_decode.axmodel
model_convert/axmodels/codec_decode_step.axmodel
```

默认会删除 `model_convert/build-*` 中间目录(比较大)。需要保留 build 目录时：

```bash
KEEP_BUILD_DIRS=1 bash 04_quant.sh
```

## 完整流程

```bash
conda activate moss-quant
bash 01_export_static_onnx.sh
bash 02_infer_onnx.sh
bash 03_generate_calib.sh
bash 04_quant.sh
```

参考：
[MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano)