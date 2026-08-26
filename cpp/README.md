# C++ AX650 inference

源码与 CMake 文件在 GitHub 仓库；编译器、BSP 和 ONNX Runtime 不随仓库发布。

```bash
TOOLCHAIN_ROOT=/data/shared/huyuan/toolchains/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu \
BSP_MSP_DIR=/data/shared/huyuan/toolchains/ax650n_bsp_sdk/msp/out \
ONNXRUNTIME_DIR=/path/to/onnxruntime-aarch64 \
bash cpp/build_ax650.sh
```

运行时模型和编译后二进制请从配套 Hugging Face 仓库下载。
