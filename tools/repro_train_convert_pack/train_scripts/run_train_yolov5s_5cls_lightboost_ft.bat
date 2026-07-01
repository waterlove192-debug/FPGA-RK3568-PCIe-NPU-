@echo off
setlocal

cd /d G:\yolov5
set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64,garbage_collection_threshold:0.8

D:\APP\Anaconda2021.5\install\envs\yuer\python.exe train.py ^
  --weights G:/traffic_detect/runs/yolov5_det/yolov5s_5cls_ratio85_noval/weights/best.pt ^
  --data G:/traffic_detect/prepared_comp_v7_ratio85_lightboost/traffic_5cls_yolov5.yaml ^
  --img 640 ^
  --batch 24 ^
  --epochs 40 ^
  --workers 4 ^
  --device 0 ^
  --optimizer SGD ^
  --cache disk ^
  --noval ^
  --project G:/traffic_detect/runs/yolov5_det ^
  --name yolov5s_5cls_lightboost_ft1 ^
  --exist-ok

endlocal
