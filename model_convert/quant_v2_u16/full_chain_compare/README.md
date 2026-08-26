# MOSS-TTS 全链路 ONNX / axmodel 对比

此目录采用两阶段对比，避免在板端执行缓慢的 ONNX Runtime：

```text
本机 moss-quant : PTQ ONNX（CPU） -> 可复制的 reference bundle
AXERA 板端       : 已验收 axmodel（NPU） -> 读取 bundle 并输出 A/B 报告
```

板端不会创建或运行 TTS / codec 的 ONNX session；它只执行 axmodel。reference bundle 中保存
本机 ONNX 的浮点 waveform、生成 audio token、prompt codes、请求配置以及每个 `.npy` 的
SHA-256，因此板端使用的文本、音色、随机 seed 和 prompt 与本机严格一致。

两者使用同一内置音色、文本、固定 seed 和 `max_new_frames`。ONNX 路径并非原始导出
ONNX，而是和已交付 axmodel 一一对应的 PTQ 输入图：`tts_prefill` 使用
`patched_moss_tts_prefill_finite_mask.onnx`，`codec_decode_step` 使用
`patched_moss_audio_tokenizer_decode_step_no_scatternd.onnx`。

默认 `sample_mode=fixed`、`streaming=false` 的实际调用图为：

```text
tts_prefill -> tts_local_fixed_sampled_frame -> tts_decode_step -> codec_decode
```

因此 `tts_local_decoder`、`tts_local_cached_step` 与 `codec_decode_step` 会在报告中被
明确标注为本模式未调用；它们不是被忽略，而是已由 `board_compare/` 的逐模型测试覆盖。
`codec_encode` 只有语音克隆才会用到。默认内置音色不调用它；指定参考 wav 时，脚本只用
ONNX Runtime 编码一次参考音频，并将同一组 prompt codes 传给两条后端，避免未交付的
`codec_encode` 影响量化 A/B 结论。

## 依赖与目录

本机 ONNX 阶段在 `moss-quant` 中运行，需要完整量化目录的 `ptq_onnx/`。板端应保留完整的
`Moss-TTS-Nano.AXERA` 工程及其同级 `MOSS-TTS-Nano` 源工程，至少包含：

```text
Moss-TTS-Nano.AXERA/python/
Moss-TTS-Nano.AXERA/model_convert/quant_v2_u16/{onnx_export,axmodels,full_chain_compare}/
MOSS-TTS-Nano/
```

板端 Python 环境需要项目既有的 TTS 依赖，以及 `onnxruntime`、`axengine`、`numpy`。
`onnxruntime` 仅供公共运行时模块初始化，不会在板端加载/执行 ONNX 图；`ptq_onnx/` 也不必
复制到板端。

## 1. 本机生成 ONNX 参考包

```bash
source /data/huyuan/miniforge3/etc/profile.d/conda.sh
conda activate moss-quant
cd model_convert/quant_v2_u16/full_chain_compare
chmod +x run_onnx_reference.sh run_axmodel_board.sh
./run_onnx_reference.sh
```

默认至多生成 32 帧。完成后会打印参考包目录，例如：

```bash
.../reports/full_chain_reference/20260723_182000/
```

确认短文本结果后，建议再测生产长度：

```bash
MAX_NEW_FRAMES=128 ./run_onnx_reference.sh --warmup
```

语音克隆的参考 wav 也只在本机经 ONNX `codec_encode` 编码一次：

```bash
./run_onnx_reference.sh --prompt-audio-path /path/reference.wav
```

## 2. 将参考包复制到板端

将上一步产生的整个 `full_chain_reference/<timestamp>/` 目录复制到板端。若主机和板端共享
文件系统，直接使用该目录即可；否则只需要复制这个小型参考包，而不是 PTQ ONNX 权重。

## 3. 板端只跑 axmodel 并比较

```bash
cd model_convert/quant_v2_u16/full_chain_compare
REFERENCE_DIR=/path/to/20260723_182000 ./run_axmodel_board.sh --warmup
```

或使用保留的一键分发入口：

```bash
STAGE=axmodel REFERENCE_DIR=/path/to/20260723_182000 ./run_full_chain_compare.sh --warmup
```

可选参数：

```bash
# 指定输出目录，不写入 reference bundle
./run_axmodel_board.sh --reference-dir /path/to/reference --output-dir /tmp/moss_ab

# 音频 cosine 低于阈值时返回非零
./run_axmodel_board.sh --reference-dir /path/to/reference --min-audio-cosine 0.98 --strict
```

## 结果

本机 reference bundle：

```text
../reports/full_chain_reference/YYYYMMDD_HHMMSS/
├── onnx.wav
├── onnx_waveform.npy              # float32，板端 cosine 的精确参考
├── onnx_audio_tokens.npy
├── prompt_audio_codes.npy
└── onnx_reference.json
```

板端在 reference bundle 中另建不覆盖的结果目录：

```text
board_axmodel_YYYYMMDD_HHMMSS/
├── axmodel.wav
├── axmodel_waveform.npy
├── axmodel_audio_tokens.npy
└── full_chain_compare.json
```

JSON 记录每条路径的端到端耗时、各模型调用次数/耗时、生成 token 帧数与首个分叉帧；音频则
按两者的共同长度计算 cosine、MSE、最大绝对误差和 PCM16 exact-match rate。长度差不会被
静默截断：原始两条 wav 的 shape 和共同比较范围都会保留在报告中。

## 四输入随机采样候选与重复诊断

三输入 local-fixed 图把 `audio_random_u` 固定成 argmax，可能跑满帧上限并进入 token 周期，
产生短语重复。四输入候选恢复 `audio_random_u`，可用下面的一键脚本在板端运行完整自回归：

```bash
cd model_convert/quant_v2_u16/full_chain_compare
bash run_board_sampling4_repetition_test.sh
```

脚本默认使用 `reports/repetition_diagnosis/onnx_today_fixed_sampling4_20260724` 中的 128 帧
基准和 `builds/tts_local_fixed_sampled_frame_sampling4_u16` 中的实验 axmodel，不会替换正式
模型。报告新增 `generation_diagnostics`，记录是否在帧上限前自然停止、唯一 token 帧数以及
最长精确周期。随机采样的离散 token 对很小的 logits 误差敏感，因此 token/audio cosine
仍保留作 A/B 诊断，但是否自然停止、是否出现周期、最终试听和 RTF 才是该候选的验收重点。

## 自回归分叉定位

若最终 wav cosine 较低，而逐模型静态输入测试通过，应使用 golden trace 定位首次离散 token
翻转。该模式不会在板端运行 ONNX：本机保存 prefill、每个 decode 和 fixed sampler 的 ONNX
reference feed/关键输出；板端只对相同 feed 运行 axmodel。

本机（`moss-quant`）生成默认前三帧的 trace：

```bash
./run_prepare_autoregressive_trace.sh
```

板端通过挂载目录直接比较：

```bash
TRACE_DIR=/data/shared/huyuan/TTS_quant/moss-tts-nano/Moss-TTS-Nano.AXERA/model_convert/quant_v2_u16/reports/autoregressive_trace/<timestamp> \
./run_board_autoregressive_trace.sh --min-cosine 0.999 --strict
```

3 帧 trace 约 75 MiB，覆盖 prefill、decode 第 0/1 步以及 local-fixed 第 0/1/2 步，足以定位
本次第 3 帧 token 分叉。报告会给出首个低 cosine 的 `global_hidden`，以及首个不完全一致的
`frame_token_ids`。
