#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PASS="${PASS:-linaro}"

echo "====LOAD_DRIVER===="
if ! lsmod | grep -q '^pango_pci_driver'; then
  echo "$PASS" | sudo -S insmod "$APP_DIR/pango_pci_driver.ko" || true
fi
if [ -e /dev/pango_pci_driver ]; then
  echo "$PASS" | sudo -S chmod 666 /dev/pango_pci_driver || true
fi
ls -l /dev/pango_pci_driver || true

echo "====BUILD_TRY===="
bash "$APP_DIR/build_pcie_kms_display_try.sh"

echo "====RUN_TRY===="
exec "$APP_DIR/pcie_kms_display_try" "$@"
