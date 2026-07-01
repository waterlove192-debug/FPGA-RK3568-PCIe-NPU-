# Best Version Paths (2026-03-24)

## Model Lock (Use These by Default)
- Detector (YOLOv6, 5 classes): `G:\traffic_detect\runs\det\yolov6n_full_v2\weights\best_ckpt.pt`
- Detector data yaml: `G:\traffic_detect\YOLOv6-main\data\traffic_mix_comp_v7_ratio.yaml`
- OCR (LPRNet, best current): `G:\traffic_detect\runs\lprnet_final_special_v2_w128\best.pt`
- OCR meta: `G:\traffic_detect\runs\lprnet_final_special_v2_w128\meta.json`

## Why This OCR Is Locked
- Training run: `lprnet_final_special_v2_w128`
- Best `val_exact_acc`: `0.8613`
- Notes: `lprnet_final_special_v2_w128_lowlr` did not exceed this best score (best `0.8603`)

## E2E Scripts
- E2E demo: `G:\traffic_detect\run_e2e_demo.py`
- Violation demo: `G:\traffic_detect\run_e2e_violation_demo.py`
- Locked one-click runner: `G:\traffic_detect\run_e2e_best_lock.bat`
- Note: `run_e2e_demo.py` now outputs per-plate color (`plate_color`, `plate_color_zh`)

## Latest Special-Plate Demos
- Scene-level special sample input (CRPD yellow/double): `G:\traffic_detect\assets\demo_inputs_special_crpd30`
- Scene-level e2e output: `G:\traffic_detect\outputs\demo\e2e_special_crpd30_v6nfull_ocrw128`
- Crop-level special-char OCR sample (`jing/gua/ling/shi/xue`): `G:\traffic_detect\outputs\demo\ocr_special_chars_cblprd30`

## RK3568 Quantized Models (Generated 2026-03-27)
- Job root: `G:\traffic_detect\06_mynpu_use\sync_endboard\rknn_jobs\job_20260327`
- DET source weights (`.pt`): `G:\traffic_detect\runs\yolov5_det\yolov5s_5cls_lightboost_ft1\weights\best.pt`
- DET ONNX: `G:\traffic_detect\06_mynpu_use\sync_endboard\rknn_jobs\job_20260327\models\yolo_det.onnx`
- DET RKNN (INT8): `G:\traffic_detect\06_mynpu_use\sync_endboard\rknn_jobs\job_20260327\models\yolo_det_int8.rknn`
- OCR source weights (`.pt`): `G:\traffic_detect\runs\lprnet_final_special_v2_w128\best.pt`
- OCR ONNX: `G:\traffic_detect\06_mynpu_use\sync_endboard\rknn_jobs\job_20260327\models\lprnet_ocr.onnx`
- OCR RKNN (INT8): `G:\traffic_detect\06_mynpu_use\sync_endboard\rknn_jobs\job_20260327\models\lprnet_ocr_int8.rknn`

## RK3568 HDMI Runtime (Current)
- Board IP: `192.168.0.101`
- Runtime dir: `/home/linaro/new_add_traffic5`
- Kept HDMI runner: `/home/linaro/new_add_traffic5/run_hdmi_visible.sh`
- Fullscreen HDMI runner: `/home/linaro/new_add_traffic5/run_hdmi_traffic5.sh`
- Main app: `/home/linaro/new_add_traffic5/pcie_preview_npu_async`
- DET model on board: `/home/linaro/new_add_traffic5/yolo_det_int8.rknn`
- OCR model on board: `/home/linaro/new_add_traffic5/lprnet_ocr_int8.rknn`
- OCR charset on board: `/home/linaro/new_add_traffic5/charset.txt`
- OCR policy in C++: only run when `license_plate` candidates exist, and run every `2` NPU frames by default (`--ocr-every`)

## Stable Main Datasets
- Main detect mix: `G:\traffic_detect\prepared_comp_v7_ratio`
- OCR mixed special set: `G:\traffic_detect\prepared\ocr_mix_special_v1`






