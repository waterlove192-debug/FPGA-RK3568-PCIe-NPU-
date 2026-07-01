#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$APP_DIR/pcie_kms_display_try.cpp"
BIN="$APP_DIR/pcie_kms_display_try"

cd "$APP_DIR"
echo "[BUILD] $SRC"
g++ -O3 -DNDEBUG -march=armv8-a+crc -mtune=cortex-a55 -std=c++17 \
  "$SRC" \
  $(pkg-config --cflags --libs opencv4 gstreamer-1.0 gstreamer-app-1.0) \
  -pthread \
  -o "$BIN"
echo "[OK] built: $BIN"
