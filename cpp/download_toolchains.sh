#!/usr/bin/env bash
set -euo pipefail

cat <<'EOF'
MOSS-TTS-Nano AX650 local toolchain configuration

This source repository does not vendor BSP/GCC/toolchain files.
The validated local paths are:
  TOOLCHAIN_ROOT=/data/shared/huyuan/toolchains/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu
  BSP_MSP_DIR=/data/shared/huyuan/toolchains/ax650n_bsp_sdk/msp/out

Build with:
  TOOLCHAIN_ROOT=/data/shared/huyuan/toolchains/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu \
  BSP_MSP_DIR=/data/shared/huyuan/toolchains/ax650n_bsp_sdk/msp/out \
  ONNXRUNTIME_DIR=/path/to/onnxruntime-aarch64 \
  bash cpp/build_ax650.sh

Do not commit toolchains, BSP SDKs, ONNX Runtime shared libraries, or cpp/bin outputs
to the GitHub source repository. The compiled binary and runtime libraries belong in
the Hugging Face model repository.
EOF
