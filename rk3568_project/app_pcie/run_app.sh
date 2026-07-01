#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

PASS="${PASS:-linaro}"
PERF_BOOST="${PERF_BOOST:-1}"
LINE_GAP_US="${LINE_GAP_US:-0}"
DISPLAY_CROP_LEFT="${DISPLAY_CROP_LEFT:-0}"
DISPLAY="${DISPLAY:-:0}"
XAUTHORITY="${XAUTHORITY:-/home/linaro/.Xauthority}"

DRIVER_KO_LOCAL="$APP_DIR/pango_pci_driver.ko"
DRIVER_KO_FALLBACK_1="/home/linaro/traffic_det_0407v2/driver/pango_pci_driver.ko"
DRIVER_KO_FALLBACK_2="/home/linaro/pcie_npu_demo/02_pcie_image_test_720p/driver/pango_pci_driver.ko"

PASS_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -gap|--gap|--line-gap-us|--line-gap)
      if [ $# -lt 2 ]; then
        echo "[ERR] missing value for $1" >&2
        exit 1
      fi
      LINE_GAP_US="$2"
      shift 2
      ;;
    -shift|--shift)
      if [ $# -lt 2 ]; then
        echo "[ERR] missing value for $1" >&2
        exit 1
      fi
      DISPLAY_CROP_LEFT="$2"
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

if [ "${PERF_BOOST}" = "1" ]; then
  echo "$PASS" | sudo -S bash -c '
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -w "$g" ] && echo performance > "$g"
done
for c in /sys/devices/system/cpu/cpu*/cpufreq; do
  if [ -r "$c/cpuinfo_max_freq" ] && [ -w "$c/scaling_max_freq" ]; then
    cat "$c/cpuinfo_max_freq" > "$c/scaling_max_freq"
  fi
done
for d in /sys/class/devfreq/*; do
  [ -w "$d/governor" ] && echo performance > "$d/governor"
  if [ -w "$d/max_freq" ] && [ -r "$d/available_frequencies" ]; then
    awk "{print \$NF}" "$d/available_frequencies" > "$d/max_freq" 2>/dev/null || true
  fi
done
' >/dev/null 2>&1 || true
fi

if ! lsmod | grep -q '^pango_pci_driver'; then
  echo "$PASS" | sudo -S insmod "$DRIVER_KO" || true
fi
if [ -e /dev/pango_pci_driver ]; then
  echo "$PASS" | sudo -S chmod 666 /dev/pango_pci_driver || true
fi

export DISPLAY
export XAUTHORITY
export AUTO_START_CAPTURE="${AUTO_START_CAPTURE:-1}"

if [ ! -x "$APP_DIR/build/app" ]; then
  make -j4
fi

exec "$APP_DIR/build/app" -shift "$DISPLAY_CROP_LEFT" -gap "$LINE_GAP_US" "${PASS_ARGS[@]}"
