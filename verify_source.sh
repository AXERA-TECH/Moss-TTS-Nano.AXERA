#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
for path in README.md model_convert python cpp configs models/README.md; do
  [[ -e "$path" ]] || { echo "[FAIL] missing $path" >&2; exit 1; }
done
if find . -type f \( -name '*.axmodel' -o -name '*.onnx' -o -name '*.data' -o -name '*.pt' -o -name '*.pth' -o -name '*.bin' \) -print -quit | grep -q .; then
  echo "[FAIL] source repository contains model or compiled artifacts" >&2
  exit 1
fi
bash -n 01_export_static_onnx.sh 02_infer_onnx.sh 03_generate_calib.sh 04_quant.sh \
  cpp/build_ax650.sh cpp/download_toolchains.sh run_cpp.sh run_python.sh
python3 -m py_compile $(find model_convert python cpp tools -type f -name '*.py' -not -path '*/__pycache__/*')
echo "[PASS] GitHub source layout has no model or compiled artifacts"
