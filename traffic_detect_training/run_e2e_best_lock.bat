@echo off
setlocal

set PY=D:\APP\Anaconda2021.5\install\envs\yuer\python.exe
set ROOT=G:\traffic_detect
set SRC=%~1

if "%SRC%"=="" (
  set SRC=G:\traffic_detect\assets\demo_inputs_curated_gt_v1
)

cd /d %ROOT%

%PY% run_e2e_demo.py ^
  --source %SRC% ^
  --output-dir G:/traffic_detect/outputs/demo/e2e_best_lock ^
  --det-weights G:/traffic_detect/runs/det/yolov6n_full_v2/weights/best_ckpt.pt ^
  --det-yaml G:/traffic_detect/YOLOv6-main/data/traffic_mix_comp_v7_ratio.yaml ^
  --ocr-weights G:/traffic_detect/runs/lprnet_final_special_v2_w128/best.pt ^
  --ocr-meta G:/traffic_detect/runs/lprnet_final_special_v2_w128/meta.json ^
  --device cuda:0 ^
  --img-size 640 ^
  --det-conf 0.35 ^
  --det-iou 0.5 ^
  --plate-class-id 2 ^
  --ocr-min-conf 0.7

endlocal
