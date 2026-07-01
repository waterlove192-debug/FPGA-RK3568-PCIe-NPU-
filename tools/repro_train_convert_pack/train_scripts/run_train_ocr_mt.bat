@echo off
setlocal

set ROOT=G:\traffic_detect
set PY=D:\APP\Anaconda2021.5\install\envs\yuer\python.exe
set CUDA_VISIBLE_DEVICES=0
set OMP_NUM_THREADS=8
set MKL_NUM_THREADS=8
set TEMP=%ROOT%\.tmp
set TMP=%ROOT%\.tmp
if not exist %TEMP% mkdir %TEMP%

cd /d %ROOT%

%PY% train_lprnet.py ^
  --data-root G:/traffic_detect/prepared/ocr_mix ^
  --output-dir G:/traffic_detect/runs/lprnet_comp_v2 ^
  --epochs 40 ^
  --batch-size 256 ^
  --workers 8 ^
  --img-h 24 ^
  --img-w 96 ^
  --lr 0.001 ^
  --device cuda:0 ^
  --amp

endlocal
