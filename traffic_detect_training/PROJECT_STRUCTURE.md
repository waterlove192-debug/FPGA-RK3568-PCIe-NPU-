# Project Structure (Clean View)

## Core Folders
- `YOLOv6-main/`: detection model code and configs.
- `prepared_comp_v6_highscore/`: current high-score training dataset.
- `runs/det/`: detection experiments and checkpoints.
- `runs/lprnet*`: OCR experiments.
- `scripts/`: custom helper scripts.
- `outputs/`: visualization and evaluation outputs.

## Core Entry Files (Use These)
- `run_build_v6_highscore.bat`: build high-score detection dataset.
- `run_train_det_v6_highscore.bat`: train current best detection setup.
- `run_train_ocr_mt.bat`: OCR training.
- `run_report_per_class_ap.bat`: per-class AP report (vehicle/person/plate/red/green).

## Data Build Scripts
- `build_comp_v6_highscore.py`: high-score dataset build with class-aware repeats.
- `build_comp_v5_fast.py`: faster dataset build variant.
- `build_balanced_det_train.py`: older balancing script.

## Eval / Analysis
- `scripts/eval/report_per_class_ap.py`: outputs JSON/CSV per-class AP report.

## Demo / Rules
- `run_e2e_demo.py`: end-to-end single/multi-image pipeline demo.
- `run_e2e_violation_demo.py`: rule-based violation demo.
- `violation_rules.py`: violation logic.

## Legacy / Temp
- `scripts/legacy/tmp_mp_test.py`: old multiprocessing check script.

## Recommended Working Order
1. `run_build_v6_highscore.bat`
2. `run_train_det_v6_highscore.bat`
3. `run_report_per_class_ap.bat G:\traffic_detect\runs\det\<run_name>`
4. `run_train_ocr_mt.bat`
5. `run_e2e_demo.py` / `run_e2e_violation_demo.py`

