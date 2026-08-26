#!/usr/bin/env bash
set -euo pipefail

TOOLCHAIN_DIR="${TOOLCHAIN_DIR:-${HOME}/axera-toolchains}"
GCC_ARCHIVE="gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu.tar.xz"
GCC_DIR="${TOOLCHAIN_DIR}/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu"
GCC_URL="https://developer.arm.com/-/media/Files/downloads/gnu-a/9.2-2019.12/binrel/${GCC_ARCHIVE}"
BSP_DIR="${TOOLCHAIN_DIR}/ax650n_bsp_sdk"

mkdir -p "${TOOLCHAIN_DIR}"

if [[ ! -d "${GCC_DIR}" ]]; then
  if [[ ! -f "${TOOLCHAIN_DIR}/${GCC_ARCHIVE}" ]]; then
    if command -v wget >/dev/null 2>&1; then
      wget -O "${TOOLCHAIN_DIR}/${GCC_ARCHIVE}" "${GCC_URL}"
    elif command -v curl >/dev/null 2>&1; then
      curl -fL "${GCC_URL}" -o "${TOOLCHAIN_DIR}/${GCC_ARCHIVE}"
    else
      echo "wget or curl is required" >&2
      exit 1
    fi
  fi
  tar -xf "${TOOLCHAIN_DIR}/${GCC_ARCHIVE}" -C "${TOOLCHAIN_DIR}"
fi

if [[ ! -d "${BSP_DIR}/.git" ]]; then
  git clone https://github.com/AXERA-TECH/ax650n_bsp_sdk.git "${BSP_DIR}"
fi

cat <<EOF

Toolchains are ready. Build with:

  export TOOLCHAIN_ROOT="${GCC_DIR}"
  export BSP_MSP_DIR="${BSP_DIR}/msp/out"
  export ONNXRUNTIME_DIR=/path/to/onnxruntime-aarch64
  bash cpp/build_ax650.sh
EOF
