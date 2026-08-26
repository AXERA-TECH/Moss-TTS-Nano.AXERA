#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEXT="今天下午三点半，我先去图书馆还书，再到附近超市购买牛奶和水果。回家后整理房间，然后给家人打电话。"

exec bash "$ROOT_DIR/run_board_decode_axmodel_test.sh" \
  --label high_precision_long \
  --text "$TEXT" \
  --chunk-max-tokens 24 \
  "$@"
