@echo off
setlocal

set ROOT=G:\traffic_detect
set PY=D:\APP\Anaconda2021.5\install\envs\yuer\python.exe
set FINAL_ROOT=
set MIX_ROOT=G:\traffic_detect\prepared\ocr_mix_special_v1

cd /d %ROOT%

for /f "delims=" %%D in ('powershell -NoProfile -Command "Get-ChildItem -Path 'G:\Dataset' -Directory -Recurse -Filter final_dataset | Where-Object { (Test-Path (Join-Path $_.FullName 'CBLPRD_330_V1')) -and (Test-Path (Join-Path $_.FullName 'CRPD')) -and (Test-Path (Join-Path $_.FullName 'CLPD')) } | Select-Object -First 1 -ExpandProperty FullName"') do (
  set FINAL_ROOT=%%D
)

if "%FINAL_ROOT%"=="" (
  echo [ERROR] final_dataset not found under G:\Dataset\*\final_dataset
  exit /b 1
)
echo [INFO] Using FINAL_ROOT=%FINAL_ROOT%

REM 1) Build OCR mix focused on special plates from final_dataset.
%PY% scripts\data\build_ocr_mix_special_from_final_dataset.py ^
  --final-root %FINAL_ROOT% ^
  --base-ocr-root G:/traffic_detect/prepared/ocr_mix ^
  --out-root %MIX_ROOT% ^
  --seed 42 ^
  --cblprd-special-train-cap 30000 ^
  --cblprd-common-train-cap 8000 ^
  --cblprd-special-val-cap 4000 ^
  --cblprd-common-val-cap 1200 ^
  --crpd-train-common-cap 15000 ^
  --crpd-val-common-cap 1800 ^
  --special-repeat 2

REM 2) Train OCR (recommended main path).
%PY% train_lprnet.py ^
  --data-root %MIX_ROOT% ^
  --output-dir G:/traffic_detect/runs/lprnet_final_special_v2 ^
  --epochs 50 ^
  --batch-size 384 ^
  --workers 8 ^
  --img-h 24 ^
  --img-w 96 ^
  --lr 0.0002 ^
  --weights G:/traffic_detect/runs/lprnet_full_ft2/best.pt ^
  --device cuda:0 ^
  --amp

endlocal
