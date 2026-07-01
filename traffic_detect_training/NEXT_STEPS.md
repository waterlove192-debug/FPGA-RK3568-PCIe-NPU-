# 下一步计划（面向比赛交付）

## 目标

在现有不完整数据条件下，优先做出“可演示、可复现、可解释”的完整闭环：检测 -> 车牌识别 -> 违章判定 -> 结果展示。

## P0（先做，1-2 天）

1. 修复验证集分布问题（最高优先级）
   - 现状：`prepared*/det_mix/val` 仅有 `license_plate`，缺少 `vehicle/person/red_light/green_light`。
   - 影响：检测模型调参与评估会偏掉，比赛现场稳定性风险大。
   - 动作：
     - 重新检查 `prepare_datasets.py` 中 BDD100K 解析逻辑（重点看 val split 是否被正确解析）。
     - 重新生成 `prepared` 与 `prepared_quick`，确保 val 至少含 5 类。

2. 固化一个“可跑通”的基线版本
   - 检测：`yolov6n_quick_v2` 或新的 quick v3。
   - OCR：`lprnet_quick_v2` 或新的 quick v3。
   - 统一在 `outputs/demo/` 生成同一批样例结果，作为答辩素材底稿。

## P1（增强效果，2-4 天）

1. 训练策略优化
   - 检测：先 quick 子集收敛，再 full 数据微调。
   - OCR：保留 `ccpd + indian + europe_crop`，提高跨域字符鲁棒性。

2. 违章规则可解释化
   - 在 `configs/violation_rules_bdd_demo.json` 中为每条规则补“场景备注 + 阈值理由”。
   - 输出中保留 `track_id + plate_text + violation`，便于现场讲解。

3. 评测集固定
   - 固定 20-50 张（图像）+ 2-3 段（序列）作为对比集。
   - 每次训练后都跑一遍，记录到 `outputs/logs/`。

## P2（比赛前冲刺，1-2 天）

1. 导出演示包
   - 保留最优权重、关键脚本、规则配置、样例输入与结果。
   - 删除无关中间产物，保证演示机拷贝后可直接运行。

2. 材料整理
   - 10 页内 PPT：问题 -> 方法 -> 数据 -> 效果 -> 局限 -> 下一步。
   - 准备 1 分钟/3 分钟两个版本讲稿。

## 建议的“马上开始”任务

1. 先修 val 集类别分布（P0-1）。
2. 重新训练一个 quick 检测模型并复跑 `run_e2e_demo.py`（P0-2）。
3. 输出一版稳定演示图和违章序列结果（P1-2）。
