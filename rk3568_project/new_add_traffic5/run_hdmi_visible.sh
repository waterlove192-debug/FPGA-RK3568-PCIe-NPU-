#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"
PASS="${PASS:-linaro}"
export DISPLAY=:0
export XAUTHORITY=/home/linaro/.Xauthority
export QT_QPA_PLATFORM=xcb
LOG="$APP_DIR/hdmi_run.log"
: > "$LOG"
echo "[INFO] $(date '+%F %T') start" | tee -a "$LOG"
DRIVER_KO_LOCAL="$APP_DIR/pango_pci_driver.ko"
DRIVER_KO_FALLBACK_1="/home/linaro/traffic_det_0407v2/driver/pango_pci_driver.ko"
DRIVER_KO_FALLBACK_2="/home/linaro/pcie_npu_demo/02_pcie_image_test_720p/driver/pango_pci_driver.ko"
if [ ! -f "$DRIVER_KO_LOCAL" ] && [ -f "$DRIVER_KO_FALLBACK_1" ]; then
  cp "$DRIVER_KO_FALLBACK_1" "$DRIVER_KO_LOCAL" || true
fi
if [ ! -f "$DRIVER_KO_LOCAL" ] && [ -f "$DRIVER_KO_FALLBACK_2" ]; then
  cp "$DRIVER_KO_FALLBACK_2" "$DRIVER_KO_LOCAL" || true
fi
DRIVER_KO="$DRIVER_KO_LOCAL"
if [ ! -f "$DRIVER_KO" ] && [ -f "$DRIVER_KO_FALLBACK_1" ]; then
  DRIVER_KO="$DRIVER_KO_FALLBACK_1"
fi
if [ ! -f "$DRIVER_KO" ] && [ -f "$DRIVER_KO_FALLBACK_2" ]; then
  DRIVER_KO="$DRIVER_KO_FALLBACK_2"
fi
echo "[INFO] DRIVER_KO=$DRIVER_KO" | tee -a "$LOG"
if ! lsmod | grep -q '^pango_pci_driver'; then
  echo "$PASS" | sudo -S insmod "$DRIVER_KO" | tee -a "$LOG" || true
fi
if [ -e /dev/pango_pci_driver ]; then
  echo "$PASS" | sudo -S chmod 666 /dev/pango_pci_driver | tee -a "$LOG" || true
fi
lsmod | grep pango_pci_driver | tee -a "$LOG" || true
ls -l /dev/pango_pci_driver | tee -a "$LOG" || true
DISPLAY=:0 XAUTHORITY=/home/linaro/.Xauthority xrandr --query | tee -a "$LOG"
DISPLAY=:0 XAUTHORITY=/home/linaro/.Xauthority xrandr \
  --output DSI-1 --off \
  --output HDMI-1 --primary --mode 1920x1080 --pos 0x0 | tee -a "$LOG" || true
exec ./pcie_preview_npu_async \
  --npu-model "$APP_DIR/yolo_det_int8.rknn" \
  --ocr-model "$APP_DIR/lprnet_ocr_int8.rknn" \
  --ocr-charset "$APP_DIR/charset.txt" \
  --ocr-every 2 \
  --ocr-plate-conf 0.30 \
  --ocr-max-plates 4 \
  --npu-every 3 \
  --npu-conf 0.50 \
  --npu-nms 0.45 \
  --no-usb \
  --net-url /mnt/usb2/test.mp4 \
  --window-x 80 --window-y 80 --window-w 640 --window-h 640 --no-fullscreen "$@" 2>&1 | tee -a "$LOG"
