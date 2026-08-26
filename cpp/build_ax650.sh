#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

TOOLCHAIN_ROOT="${TOOLCHAIN_ROOT:-/data/shared/huyuan/toolchains/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu}"
BSP_MSP_DIR="${BSP_MSP_DIR:-/data/shared/huyuan/toolchains/ax650n_bsp_sdk/msp/out}"
ONNXRUNTIME_DIR="${ONNXRUNTIME_DIR:-${SCRIPT_DIR}/third_party/onnxruntime_1.23.2}"
ONNXRUNTIME_INCLUDE_DIR="${ONNXRUNTIME_INCLUDE_DIR:-${ONNXRUNTIME_DIR}/include}"
ONNXRUNTIME_LIBRARY="${ONNXRUNTIME_LIBRARY:-${ONNXRUNTIME_DIR}/lib/libonnxruntime.so}"
BUILD_DIR="${SCRIPT_DIR}/build/ax650"

mkdir -p "${BUILD_DIR}" "${SCRIPT_DIR}/bin"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux \
  -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-gcc" \
  -DCMAKE_CXX_COMPILER="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-g++" \
  -DBSP_MSP_DIR="${BSP_MSP_DIR}" \
  -DONNXRUNTIME_DIR="${ONNXRUNTIME_DIR}" \
  -DONNXRUNTIME_INCLUDE_DIR="${ONNXRUNTIME_INCLUDE_DIR}" \
  -DONNXRUNTIME_LIBRARY="${ONNXRUNTIME_LIBRARY}"

cmake --build "${BUILD_DIR}" -j"$(nproc)"
cp "${BUILD_DIR}/moss_tts_axmodel" "${SCRIPT_DIR}/bin/"
ORT_REAL_LIBRARY="$(realpath "${ONNXRUNTIME_LIBRARY}")"
ORT_BASENAME="$(basename "${ORT_REAL_LIBRARY}")"
ORT_SONAME="$(readelf -d "${ORT_REAL_LIBRARY}" | awk '/SONAME/ {gsub(/[\[\]]/, "", $NF); print $NF; exit}')"
cp -a "${ORT_REAL_LIBRARY}" "${SCRIPT_DIR}/bin/${ORT_BASENAME}"
ln -sfn "${ORT_BASENAME}" "${SCRIPT_DIR}/bin/libonnxruntime.so"
if [[ -n "${ORT_SONAME}" && "${ORT_SONAME}" != "${ORT_BASENAME}" ]]; then
  ln -sfn "${ORT_BASENAME}" "${SCRIPT_DIR}/bin/${ORT_SONAME}"
fi
if [[ -f "${ONNXRUNTIME_DIR}/lib/libonnxruntime_providers_shared.so" ]]; then
  cp -a "${ONNXRUNTIME_DIR}/lib/libonnxruntime_providers_shared.so" "${SCRIPT_DIR}/bin/"
fi

echo "built: ${SCRIPT_DIR}/bin/moss_tts_axmodel"
echo "copy cpp/bin/moss_tts_axmodel to board project root, then run cpp/README.md command"
