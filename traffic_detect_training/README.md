# traffic_detect_training

这是交通检测项目对应的训练与评测子工程，负责 5 类目标检测、车牌 OCR、规则演示、每类 AP 评估，以及板端 RKNN 部署前的前置流程整理。

## 这个子项目解决什么问题

它不是板端推理程序，而是板端模型和规则能力背后的训练流程，主要负责：

- 训练交通场景 5 类检测模型
- 训练车牌 OCR 模型
- 构建和清洗混合数据集
- 评估每一类目标的 AP
- 跑检测 + OCR + 规则的端到端演示
- 为 RK3568 部署准备检测 / OCR 模型来源

## 当前训练目标

当前检测类别固定为 5 类：

- `vehicle`
- `person`
- `license_plate`
- `red_light`
- `green_light`

违规规则演示侧已经保留：

- `red_light_running`
- `wrong_way`
- `jaywalking`
- `stop_line_violation_image`

其中板端当前已重点跑通 `red_light_running` 和 `wrong_way`。

## 数据集构成

### 检测数据来源

- `BDD100K`
  提供 `vehicle / person / red_light / green_light`
- `CCPD`
  提供 `license_plate`
- `Indian plate dataset`
  提供 `license_plate`
- `Europe / EU-US plate images`
  提供 `license_plate`

### OCR 数据来源

OCR 当前混合数据集来源包括：

- `CBLPRD`
- `CRPD`
- `CLPD`
- `CCPD`
- `Indian`
- `Europe crop`

当前统计中，OCR 清洗后数据规模为：

- 训练样本总数：`102129`
- 验证样本总数：`9859`

## 当前结果

- OCR 最佳验证精确率：`val_exact_acc = 0.8613`
- 当前一版 5 类检测评估中：
  - 总体 `AP50 = 0.2778`
  - `license_plate AP50 = 0.9724`

这说明当前训练工程已经把车牌相关链路做得比较扎实，交通灯和行人类还在继续补数据和做均衡优化。

## 推荐使用顺序

1. 先用 `prepare_datasets.py` 和 `scripts/data/` 下脚本重建检测 / OCR 数据集
2. 用 `run_train_yolov5s_5cls_best_v2.bat` 或 `run_train_yolov5s_5cls_lightboost_ft.bat` 跑检测训练
3. 用 `run_report_per_class_ap.bat` 输出每类 AP 报告
4. 用 `run_train_ocr_mt.bat`、`run_train_ocr_stage2_ft2.bat`、`run_build_and_train_ocr_final_v1.bat` 跑 OCR 训练
5. 用 `run_e2e_demo.py` 和 `run_e2e_violation_demo.py` 验证检测、OCR 和规则闭环

## 目录说明

- `YOLOv6-main/`
  检测训练代码
- `configs/`
  数据集配置、规则配置、训练配置
- `scripts/data/`
  检测 / OCR 数据集构建与合并脚本
- `scripts/eval/`
  每类 AP 报告与端到端结果评估
- `run_e2e_demo.py`
  检测 + OCR + 车牌颜色演示
- `run_e2e_violation_demo.py`
  规则演示脚本
- `violation_rules.py`
  违规规则核心实现

## 与板端工程的关系

这个子项目主要回答“模型怎么训练出来、怎么评估、怎么验证”；
根目录下的 FPGA / RK3568 工程主要回答“模型怎么上板、怎么跑起来、怎么演示”。

两个部分合起来，才是完整的项目闭环。
