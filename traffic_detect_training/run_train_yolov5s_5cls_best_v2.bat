@echo off
setlocal

cd /d G:\yolov5
set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

REM Train without per-epoch val to avoid host RAM spikes on large val set.
D:\APP\Anaconda2021.5\install\envs\yuer\python.exe train.py ^
  --weights G:/yolov5/yolov5s.pt ^
  --data G:/traffic_detect/prepared_comp_v7_ratio85_lightboost/traffic_5cls_yolov5.yaml ^
  --img 640 ^
  --batch 24 ^
  --epochs 100 ^
  --workers 8 ^
  --device 0 ^
  --optimizer SGD ^
  --cache disk ^
  --noval ^
  --project G:/traffic_detect/runs/yolov5_det ^
  --name yolov5s_5cls_best_v2 ^
  --exist-ok

endlocal
