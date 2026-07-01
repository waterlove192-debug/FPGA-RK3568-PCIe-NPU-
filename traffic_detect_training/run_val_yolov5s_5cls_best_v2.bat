@echo off
setlocal

cd /d G:\yolov5

REM Manual evaluation with smaller batch/workers for stability.
D:\APP\Anaconda2021.5\install\envs\yuer\python.exe val.py ^
  --weights G:/traffic_detect/runs/yolov5_det/yolov5s_5cls_best_v2/weights/best.pt ^
  --data G:/traffic_detect/prepared_comp_v7_ratio85_lightboost/traffic_5cls_yolov5.yaml ^
  --img 640 ^
  --batch-size 16 ^
  --workers 2 ^
  --device 0 ^
  --project G:/traffic_detect/runs/yolov5_det ^
  --name yolov5s_5cls_best_v2_val ^
  --exist-ok

endlocal
