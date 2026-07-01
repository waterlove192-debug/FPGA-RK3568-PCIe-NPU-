#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$APP_DIR/pcie_preview_npu_async.cpp"
BIN="$APP_DIR/pcie_preview_npu_async"

APP_PCIE_ROOT="/home/linaro/traffic_det_0407v2/app_pcie"
if [ ! -f "$APP_PCIE_ROOT/sources/ztu/cv.hpp" ]; then
  echo "[ERR] missing dependency: $APP_PCIE_ROOT/sources/ztu/cv.hpp"
  echo "[ERR] please copy ztu folder into /home/linaro/traffic_det_0407v2/app_pcie/sources"
  exit 1
fi
if [ ! -d "$APP_PCIE_ROOT/includes" ] || [ ! -d "$APP_PCIE_ROOT/sources" ]; then
  echo "[ERR] app_pcie include/source path not found under: $APP_PCIE_ROOT"
  exit 1
fi
INC1="$APP_PCIE_ROOT/includes"
INC2="$APP_PCIE_ROOT/sources"

cd "$APP_DIR"

echo "[BUILD] $SRC"
echo "[BUILD] include root: $APP_PCIE_ROOT"
g++ -O3 -DNDEBUG -march=armv8-a+crc -mtune=cortex-a55 -std=c++17 \
  "$SRC" \
  -I"$INC1" -I"$INC2" \
  $(pkg-config --cflags --libs opencv4) \
  -lrknnrt -pthread \
  -o "$BIN"

echo "[OK] built: $BIN"
