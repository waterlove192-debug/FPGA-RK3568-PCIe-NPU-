#!/usr/bin/env bash
set -euo pipefail

PASS="${PASS:-linaro}"
DISPLAY_ID="${DISPLAY_ID:-:0}"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$APP_DIR/pcie_preview_npu_async"
BUILD_SH="$APP_DIR/build_pcie_npu_async.sh"
SRC_CPP="$APP_DIR/pcie_preview_npu_async.cpp"
BUTTON_DEV="${BUTTON_DEV:-/dev/input/by-path/platform-adc-keys-event}"
BUTTON_CODE="${BUTTON_CODE:-115}"
BUTTON_SWITCH="${BUTTON_SWITCH:-1}"
BUTTON_DEBOUNCE_MS="${BUTTON_DEBOUNCE_MS:-260}"

DRIVER_KO_LOCAL="$APP_DIR/pango_pci_driver.ko"
DRIVER_KO_FALLBACK_1="/home/linaro/traffic_det_0407v2/driver/pango_pci_driver.ko"
DRIVER_KO_FALLBACK_2="/home/linaro/pcie_npu_demo/02_pcie_image_test_720p/driver/pango_pci_driver.ko"

mount_usb_reader() {
  # Device names may switch (sda/sdb/...) after plugging USB camera.
  # Prefer stable labels, then fallback to any USB VFAT partition.
  [ -d /mnt/usb1 ] || echo "$PASS" | sudo -S mkdir -p /mnt/usb1 >/dev/null 2>&1 || true
  [ -d /mnt/usb2 ] || echo "$PASS" | sudo -S mkdir -p /mnt/usb2 >/dev/null 2>&1 || true

  ensure_label_mount() {
    local mnt="$1"
    local want_dev="$2"
    [ -e "$want_dev" ] || return 1

    if mountpoint -q "$mnt"; then
      local src real_src real_want
      src="$(findmnt -n -o SOURCE --target "$mnt" 2>/dev/null || true)"
      real_src="$(readlink -f "$src" 2>/dev/null || echo "$src")"
      real_want="$(readlink -f "$want_dev" 2>/dev/null || echo "$want_dev")"
      if [ -n "$real_src" ] && [ -n "$real_want" ] && [ "$real_src" != "$real_want" ]; then
        # If source mismatches label target, unstack any old mounts first.
        while mountpoint -q "$mnt"; do
          echo "$PASS" | sudo -S umount "$mnt" >/dev/null 2>&1 || break
        done
      fi
    fi

    mountpoint -q "$mnt" || echo "$PASS" | sudo -S mount -t vfat "$want_dev" "$mnt" >/dev/null 2>&1 || true
    mountpoint -q "$mnt"
  }

  ensure_label_mount /mnt/usb1 /dev/disk/by-label/boot || true
  ensure_label_mount /mnt/usb2 /dev/disk/by-label/BIG_HEAD || true

  if ! mountpoint -q /mnt/usb2; then
    while read -r dev fstype label tran; do
      [ "$fstype" = "vfat" ] || continue
      [ "$tran" = "usb" ] || continue
      [ "$label" = "boot" ] && continue
      echo "$PASS" | sudo -S mount -t vfat "$dev" /mnt/usb2 >/dev/null 2>&1 && break || true
    done < <(lsblk -pnro NAME,FSTYPE,LABEL,TRAN 2>/dev/null)
  fi
  if ! mountpoint -q /mnt/usb1; then
    while read -r dev fstype _label tran; do
      [ "$fstype" = "vfat" ] || continue
      [ "$tran" = "usb" ] || continue
      echo "$PASS" | sudo -S mount -t vfat "$dev" /mnt/usb1 >/dev/null 2>&1 && break || true
    done < <(lsblk -pnro NAME,FSTYPE,LABEL,TRAN 2>/dev/null)
  fi
}

apply_perf_boost() {
  if [ "${PERF_BOOST:-1}" != "1" ]; then
    return 0
  fi
  echo "====PERF_BOOST===="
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
  echo "[INFO] PERF_BOOST=${PERF_BOOST:-1}"
}

print_perf_status() {
  echo "====PERF_STATUS===="
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    [ -d "$c" ] || continue
    cpu_name=$(basename "$c")
    gov="$(cat "$c/cpufreq/scaling_governor" 2>/dev/null || echo n/a)"
    cur="$(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null || echo n/a)"
    max="$(cat "$c/cpufreq/scaling_max_freq" 2>/dev/null || echo n/a)"
    info_max="$(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo n/a)"
    echo "[CPU] $cpu_name gov=$gov cur=$cur max=$max info_max=$info_max"
  done

  for d in /sys/class/devfreq/*; do
    [ -d "$d" ] || continue
    name="$(basename "$d")"
    gov="$(cat "$d/governor" 2>/dev/null || echo n/a)"
    cur="$(cat "$d/cur_freq" 2>/dev/null || echo n/a)"
    max="$(cat "$d/max_freq" 2>/dev/null || echo n/a)"
    echo "[DEVFREQ] $name gov=$gov cur=$cur max=$max"
  done
}

find_model() {
  for p in \
    "$APP_DIR/best_rk3568.rknn" \
    "/home/linaro/pcie_npu_demo/02_pcie_image_test_720p/app_pcie/build/best_rk3568.rknn" \
    "/home/linaro/pcie_npu_demo/02_pcie_image_test_720p/app_pcie/best_rk3568.rknn"
  do
    if [ -f "$p" ]; then
      echo "$p"
      return 0
    fi
  done
  return 1
}

find_media() {
  for p in \
    "/mnt/usb2/cross_redled.mp4" \
    "/mnt/usb2/cross_redled1.mp4" \
    "/mnt/usb2/cross_led1.mp4" \
    "/media/linaro/BIG_HEAD/cross_redled.mp4" \
    "/media/linaro/BIG_HEAD/cross_redled1.mp4" \
    "/media/linaro/BIG_HEAD/test.mp4" \
    "/media/linaro/*/test.mp4" \
    "/mnt/usb2/test.mp4" \
    "/mnt/usb1/test.mp4" \
    "/mnt/usb*/test.mp4"
  do
    f=$(ls $p 2>/dev/null | head -n1 || true)
    if [ -n "${f}" ] && [ -f "$f" ]; then
      echo "$f"
      return 0
    fi
  done
  for d in /mnt/usb2 /mnt/usb1 /media/linaro/BIG_HEAD; do
    [ -d "$d" ] || continue
    f=$(find "$d" -maxdepth 2 -type f \( -iname "*.mp4" -o -iname "*.avi" -o -iname "*.mkv" \) 2>/dev/null | head -n1 || true)
    if [ -n "${f}" ] && [ -f "$f" ]; then
      echo "$f"
      return 0
    fi
  done
  return 1
}

find_ocr_model() {
  for p in \
    "$APP_DIR/lprnet_ocr_int8.rknn" \
    "/home/linaro/new_add/lprnet_ocr_int8.rknn"
  do
    if [ -f "$p" ]; then
      echo "$p"
      return 0
    fi
  done
  return 1
}

find_charset() {
  for p in \
    "$APP_DIR/charset.txt" \
    "/home/linaro/new_add/charset.txt"
  do
    if [ -f "$p" ]; then
      echo "$p"
      return 0
    fi
  done
  return 1
}

echo "====LOAD_DRIVER===="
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
echo "[INFO] DRIVER_KO=$DRIVER_KO"
if ! lsmod | grep -q '^pango_pci_driver'; then
  echo "$PASS" | sudo -S insmod "$DRIVER_KO" || true
fi
if [ -e /dev/pango_pci_driver ]; then
  echo "$PASS" | sudo -S chmod 666 /dev/pango_pci_driver || true
fi
lsmod | grep pango_pci_driver || true
ls -l /dev/pango_pci_driver || true
apply_perf_boost
print_perf_status

echo "====MOUNT_MEDIA===="
mount_usb_reader
mount | egrep '/mnt/usb|/media' || true
if [ -e "$BUTTON_DEV" ]; then
  echo "$PASS" | sudo -S chmod 666 "$BUTTON_DEV" >/dev/null 2>&1 || true
  ls -l "$BUTTON_DEV" || true
else
  echo "[WARN] button device not found: $BUTTON_DEV"
fi
for k in /dev/input/by-path/platform-adc-keys-event /dev/input/by-path/platform-fdd40000.i2c-platform-rk805-pwrkey-event /dev/input/event3 /dev/input/event1; do
  [ -e "$k" ] || continue
  echo "$PASS" | sudo -S chmod 666 "$k" >/dev/null 2>&1 || true
done
for v in /dev/video0 /dev/video1 /dev/video2 /dev/video3; do
  [ -e "$v" ] || continue
  echo "$PASS" | sudo -S chmod 666 "$v" >/dev/null 2>&1 || true
done

MODEL="$(find_model || true)"
MEDIA="$(find_media || true)"
OCR_MODEL="$(find_ocr_model || true)"
OCR_CHARSET="$(find_charset || true)"

echo "====BUILD===="
if [ ! -x "$BIN" ] || [ "$SRC_CPP" -nt "$BIN" ] || [ "${SRC_REBUILD:-0}" = "1" ]; then
  bash "$BUILD_SH"
fi

echo "====RUN===="
RUN_CMD=("$BIN")
USER_ARGS=("$@")

has_npu_every=0
has_npu_model=0
has_ocr_every=0
has_ocr_model=0
has_ocr_charset=0
has_no_ocr=0
has_net_url=0
has_button_dev=0
has_button_code=0
has_no_button_switch=0
has_button_debounce=0
for ((i=0; i<${#USER_ARGS[@]}; i++)); do
  a="${USER_ARGS[i]}"
  if [ "$a" = "--npu-every" ]; then
    has_npu_every=1
  elif [ "$a" = "--npu-model" ]; then
    has_npu_model=1
  elif [ "$a" = "--ocr-every" ]; then
    has_ocr_every=1
  elif [ "$a" = "--ocr-model" ]; then
    has_ocr_model=1
  elif [ "$a" = "--ocr-charset" ]; then
    has_ocr_charset=1
  elif [ "$a" = "--no-ocr" ]; then
    has_no_ocr=1
  elif [ "$a" = "--net-url" ]; then
    has_net_url=1
    if [ $((i+1)) -lt ${#USER_ARGS[@]} ]; then
      net_url_path="${USER_ARGS[i+1]}"
      if [ -n "$net_url_path" ] && [ ! -f "$net_url_path" ]; then
        net_url_base="$(basename "$net_url_path")"
        for alt in "/mnt/usb2/$net_url_base" "/media/linaro/BIG_HEAD/$net_url_base" "/mnt/usb1/$net_url_base"; do
          if [ -f "$alt" ]; then
            echo "[INFO] remap --net-url: $net_url_path -> $alt"
            USER_ARGS[i+1]="$alt"
            break
          fi
        done
      fi
    fi
  elif [ "$a" = "--button-dev" ]; then
    has_button_dev=1
  elif [ "$a" = "--button-code" ]; then
    has_button_code=1
  elif [ "$a" = "--button-debounce-ms" ]; then
    has_button_debounce=1
  elif [ "$a" = "--no-button-switch" ]; then
    has_no_button_switch=1
  fi
done

if [ $has_net_url -eq 0 ]; then
  if [ -n "$MEDIA" ]; then
    RUN_CMD+=(--net-url "$MEDIA")
  else
    echo "[WARN] no media file found under /media or /mnt/usb*"
  fi
fi
if [ "$BUTTON_SWITCH" = "1" ] && [ $has_no_button_switch -eq 0 ]; then
  if [ $has_button_dev -eq 0 ]; then
    RUN_CMD+=(--button-dev "$BUTTON_DEV")
  fi
  if [ $has_button_code -eq 0 ]; then
    RUN_CMD+=(--button-code "$BUTTON_CODE")
  fi
  if [ $has_button_debounce -eq 0 ]; then
    RUN_CMD+=(--button-debounce-ms "$BUTTON_DEBOUNCE_MS")
  fi
else
  RUN_CMD+=(--no-button-switch)
fi
if [ $has_npu_model -eq 0 ]; then
  if [ -n "$MODEL" ]; then
    RUN_CMD+=(--npu-model "$MODEL")
  else
    echo "[WARN] no rknn model found; run with --no-npu fallback"
    RUN_CMD+=(--no-npu)
  fi
fi
if [ $has_npu_every -eq 0 ]; then
  RUN_CMD+=(--npu-every 3)
fi
if [ $has_no_ocr -eq 0 ]; then
  if [ $has_ocr_model -eq 0 ] && [ -n "$OCR_MODEL" ]; then
    RUN_CMD+=(--ocr-model "$OCR_MODEL")
  fi
  if [ $has_ocr_charset -eq 0 ] && [ -n "$OCR_CHARSET" ]; then
    RUN_CMD+=(--ocr-charset "$OCR_CHARSET")
  fi
  if [ $has_ocr_every -eq 0 ]; then
    RUN_CMD+=(--ocr-every 2)
  fi
fi
RUN_CMD+=("${USER_ARGS[@]}")
export DISPLAY="$DISPLAY_ID"
export XAUTHORITY="${XAUTHORITY:-/home/linaro/.Xauthority}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
echo "[ENV] DISPLAY=$DISPLAY XAUTHORITY=$XAUTHORITY QT_QPA_PLATFORM=$QT_QPA_PLATFORM"
printf '[CMD] '; printf '%q ' "${RUN_CMD[@]}"; echo
exec "${RUN_CMD[@]}"
