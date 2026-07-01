# 训练与模型转换复现包说明

目录：`tools/repro_train_convert_pack`

## 1) 训练主脚本（train_scripts）
- run_train_yolov5s_5cls_best_v2.bat
- run_train_yolov5s_5cls_lightboost_ft.bat
- run_train_ocr_mt.bat
- run_train_ocr_stage2_ft2.bat
- run_train_ocr_special_ft3.bat
- run_build_and_train_ocr_final_v1.bat
- run_report_per_class_ap.bat
- train_lprnet.py

## 2) 数据集配置（dataset_configs）
- dataset_v2_clean.json
- traffic_5cls_yolov5.yaml
- traffic_mix_comp_v7_ratio.yaml
- ocr_mix_special_v1_stats.json
- ocr_charset_special_v1.txt

## 3) 训练权重（weights_pt）
- det_best_yolov5s_5cls_lightboost_ft1.pt
- ocr_best_lprnet_final_special_v2_w128.pt
- ocr_best_lprnet_final_special_v2_w128_meta.json

## 4) 模型转换与部署产物（convert_job_20260327）
- benchmark_rknn.py
- convert_lprnet_onnx_to_rknn.py
- det_dataset.txt
- ocr_dataset.txt
- models/yolo_det.onnx
- models/yolo_det_int8.rknn
- models/lprnet_ocr.onnx
- models/lprnet_ocr_int8.rknn

## 5) 建议复现顺序
1. 先看 `BEST_PATHS.md` 明确最终锁定版本路径。
2. 按 `train_scripts` 先训练检测，再训练OCR（含special增强）。
3. 用 `weights_pt` 对照训练输出是否一致。
4. 参考 `convert_job_20260327` 完成 ONNX->RKNN 转换与量化。
5. 将 `*.rknn` 放到 RK 运行目录联调。

## 6) 说明
- 本包是从 `G:\traffic_detect` 提取的关键复现文件集合。
- 为控制体积，未整包复制大规模原始数据集与全部校准图片。
- 若需要“全量可离线复现”，再额外拷贝原始数据目录（prepared / Dataset）。
