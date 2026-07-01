@echo off
setlocal

set ROOT=G:\traffic_detect
set PY=D:\APP\Anaconda2021.5\install\envs\yuer\python.exe
set SPECIAL_ROOT=G:\traffic_detect\prepared\ocr_special_cn

cd /d %ROOT%

REM 1) Merge special-plate OCR manifests into current ocr_mix manifests.
%PY% scripts\data\merge_ocr_special_manifests.py ^
  --base-root G:/traffic_detect/prepared/ocr_mix ^
  --special-root %SPECIAL_ROOT% ^
  --out-train G:/traffic_detect/prepared/ocr_mix/labels/train_with_special.txt ^
  --out-val G:/traffic_detect/prepared/ocr_mix/labels/val_with_special.txt ^
  --train-repeat 4

REM 2) Fine-tune OCR with merged manifests.
%PY% train_lprnet.py ^
  --data-root G:/traffic_detect/prepared/ocr_mix ^
  --train-manifest G:/traffic_detect/prepared/ocr_mix/labels/train_with_special.txt ^
  --val-manifest G:/traffic_detect/prepared/ocr_mix/labels/val_with_special.txt ^
  --output-dir G:/traffic_detect/runs/lprnet_special_ft3 ^
  --epochs 60 ^
  --batch-size 256 ^
  --workers 4 ^
  --img-h 24 ^
  --img-w 96 ^
  --lr 0.0002 ^
  --weights G:/traffic_detect/runs/lprnet_full_ft2/best.pt ^
  --device cuda:0 ^
  --amp

endlocal

