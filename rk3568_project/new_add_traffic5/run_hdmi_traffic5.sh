#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"
export DISPLAY=${DISPLAY:-:0}
export XAUTHORITY=${XAUTHORITY:-/home/linaro/.Xauthority}
export QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-xcb}
PERF_BOOST=${PERF_BOOST:-1}
NPU_EVERY=${NPU_EVERY:-3}
NPU_CONF=${NPU_CONF:-0.35}
NPU_NMS=${NPU_NMS:-0.45}
OCR_EVERY=${OCR_EVERY:-4}
OCR_DRAW_EVERY=${OCR_DRAW_EVERY:-3}
DISPLAY_EVERY=${DISPLAY_EVERY:-4}
OCR_PLATE_CONF=${OCR_PLATE_CONF:-0.45}
OCR_MAX_PLATES=${OCR_MAX_PLATES:-5}
LINE_GAP_US=${LINE_GAP_US:-0}
CV_THREADS=${CV_THREADS:-1}
WIN_W=${WIN_W:-640}
WIN_H=${WIN_H:-640}
FULLSCREEN=${FULLSCREEN:-0}
NET_URL=${NET_URL:-}
PASS_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -gap|--gap)
      if [ $# -lt 2 ]; then
        echo "[ERR] missing value for $1" >&2
        exit 1
      fi
      LINE_GAP_US="$2"
      shift 2
      ;;
    -npu-every|--npu-every)
      if [ $# -lt 2 ]; then
        echo "[ERR] missing value for $1" >&2
        exit 1
      fi
      NPU_EVERY="$2"
      shift 2
      ;;
    -cv-threads|--cv-threads)
      if [ $# -lt 2 ]; then
        echo "[ERR] missing value for $1" >&2
        exit 1
      fi
      CV_THREADS="$2"
      shift 2
      ;;
    -perf|--perf)
      if [ $# -lt 2 ]; then
        echo "[ERR] missing value for $1" >&2
        exit 1
      fi
      PERF_BOOST="$2"
      shift 2
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done
DISPLAY="$DISPLAY" XAUTHORITY="$XAUTHORITY" xrandr \
  --output DSI-1 --off \
  --output HDMI-1 --primary --mode 1920x1080 --pos 0x0 >/dev/null 2>&1 || true
ARGS=(
  --npu-model "$APP_DIR/yolo_det_int8.rknn" \
  --ocr-model "$APP_DIR/lprnet_ocr_int8.rknn" \
  --ocr-charset "$APP_DIR/charset.txt" \
  --ocr-every "$OCR_EVERY" \
  --display-every "$DISPLAY_EVERY" \
  --ocr-plate-conf "$OCR_PLATE_CONF" \
  --ocr-max-plates "$OCR_MAX_PLATES" \
  --npu-every "$NPU_EVERY" \
  --npu-conf "$NPU_CONF" \
  --npu-nms "$NPU_NMS" \
  --line-gap-us "$LINE_GAP_US" \
  --cv-threads "$CV_THREADS" \
  --window-x 0 --window-y 0 --window-w "$WIN_W" --window-h "$WIN_H"
)
if [ "$FULLSCREEN" = "1" ]; then
  ARGS+=(--fullscreen)
else
  ARGS+=(--no-fullscreen)
fi
if [ -n "$NET_URL" ]; then
  ARGS+=(--net-url "$NET_URL")
fi
exec env PERF_BOOST="$PERF_BOOST" bash ./run_pcie_npu_onekey.sh \
  --ocr-draw-every "$OCR_DRAW_EVERY" \
  "${ARGS[@]}" "${PASS_ARGS[@]}"
