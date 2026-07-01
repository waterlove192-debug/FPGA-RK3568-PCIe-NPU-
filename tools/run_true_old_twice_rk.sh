#!/bin/sh
set -e

APP_DIR=$(echo /userdata/linaro_old_compare/*1280720*/app_pcie)
export DISPLAY=:0
export XAUTHORITY=/home/linaro/.Xauthority

cd "$APP_DIR"

for n in 1 2; do
  echo "RUN:$n START $(date '+%F %T')"
  timeout 20s sh -c 'yes y | ./build/app' >"/tmp/true_old_run${n}.log" 2>&1 || true
  echo "RUN:$n END $(date '+%F %T')"
  sleep 2
done
