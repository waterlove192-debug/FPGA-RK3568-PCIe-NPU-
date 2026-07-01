@echo off
setlocal

cd /d G:\yolov5

D:\APP\Anaconda2021.5\install\envs\yuer\python.exe val.py ^
  --weights G:/traffic_detect/runs/yolov5_det/yolov5s_5cls_lightboost_ft1/weights/best.pt ^
  --data G:/traffic_detect/prepared_comp_v7_ratio85_lightboost/traffic_5cls_yolov5.yaml ^
  --img 640 ^
  --batch 4 ^
  --workers 0 ^
  --device 0 ^
  --save-json ^
  --project G:/traffic_detect/runs/yolov5_det ^
  --name yolov5s_5cls_lightboost_ft1_manual_val ^
  --exist-ok

endlocal
