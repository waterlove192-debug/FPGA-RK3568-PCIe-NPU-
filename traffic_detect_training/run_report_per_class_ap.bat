@echo off
setlocal

set ROOT=G:\traffic_detect
set PY=D:\APP\Anaconda2021.5\install\envs\yuer\python.exe

cd /d %ROOT%

if "%~1"=="" (
  %PY% scripts\eval\report_per_class_ap.py --det-root G:/traffic_detect/runs/det
) else (
  %PY% scripts\eval\report_per_class_ap.py --run-dir %~1
)

endlocal
