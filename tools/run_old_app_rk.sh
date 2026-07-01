#!/bin/sh
cd /home/linaro/traffic_det_0407v2/app_pcie || exit 1
export DISPLAY=:0
export XAUTHORITY=/home/linaro/.Xauthority
export AUTO_START_CAPTURE=${AUTO_START_CAPTURE:-1}
exec ./build/app
