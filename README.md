# FPGA-RK3568-PCIe-NPU-

这是一个基于 FPGA + RK3568 的边缘交通感知系统项目。整套工程把 FPGA 侧视频采集与 PCIe 传输、RK3568 侧 NPU 推理、车牌 OCR、车牌颜色判别、违规行为识别和 HDMI 可视化显示打通成了一个完整闭环。

## 项目能做什么

- 支持三路输入源独占切换：`PCIe 实时视频流 / SD(U盘)本地视频 / USB 摄像头`
- RK3568 NPU 侧完成 5 类目标检测：
  `vehicle`、`person`、`license_plate`、`red_light`、`green_light`
- 车牌检测后按需触发 OCR，不是每帧都全量识别，减少板端开销
- 支持车牌字符识别、车牌颜色判别和新能源车牌相关后处理
- 支持基于轨迹和规则的违规识别，当前已经跑通：
  `red_light_running`、`wrong_way`
- HDMI / GUI 可视化界面可叠加显示：
  目标框、类别、`track_id`、车牌号、车牌颜色、违规事件
- 提供一键运行脚本，自动完成驱动加载、拉频、介质挂载、模型加载和演示启动

## 系统链路

`OV5640/视频输入 -> FPGA采集与640x640重整形 -> DDR3缓存 -> PCIe DMA -> RK3568驱动 -> 异步NPU检测 -> OCR/颜色后处理 -> 规则引擎 -> HDMI显示`

其中 FPGA 负责高吞吐、确定性更强的采集和传输，RK3568 负责多源切换、AI 推理、规则判断和界面显示。

## 关键功能说明

### 1. 三路输入切换

当前板端已经跑通三类源的独占切换：

- `PCIe`：FPGA 实时送流
- `SD/U盘视频`：本地演示视频输入
- `USB Camera`：外接摄像头输入

现有运行日志中已经验证三路切换流程可用，切换后仍可继续检测和显示。

### 2. NPU 推理端

板端主程序为 `rk3568_project/new_add_traffic5/pcie_preview_npu_async.cpp`，核心能力包括：

- 异步 NPU 推理
- 5 类目标检测
- 车牌候选框筛选
- 仅在存在 `license_plate` 候选时触发 OCR
- 基于多帧结果稳定车牌颜色
- 将检测、OCR、颜色和违规信息统一叠加显示

### 3. OCR 与车牌后处理

OCR 侧当前不是简单“识别字符”而已，还包含：

- 车牌框裁剪后再送入 OCR
- 支持按置信度控制显示
- 支持按 `--ocr-every` 做间隔触发
- 支持车牌颜色判别：蓝 / 黄 / 绿 / 白 / 黑
- 对新能源车牌与部分特殊字符场景做了后处理修正

### 4. 违规识别

当前板端规则已经明确落在代码里，不是单纯画线展示：

- `red_light_running`
  结合红绿灯状态、车辆轨迹和停止线位置触发
- `wrong_way`
  基于车辆历史轨迹、允许方向向量、位移阈值和余弦相似度判断

训练与演示工程中还保留了 `jaywalking`、`stop_line` 等可继续扩展的规则接口。

## 当前完成度

这个项目目前已经不是单点代码，而是完整的板级闭环系统：

- FPGA 采集、DDR3 缓存、PCIe DMA、RK3568 驱动、NPU 推理、OCR、规则显示已经串通
- 三路输入源切换已经跑通
- 板端一键运行和按键切换流程已经具备演示能力
- PCIe 源演示日志中，源帧率约 `46.6 FPS`，当前配置下 NPU 推理约 `9.9 FPS`

模型效果方面，当前版本更偏“闭环可演示 + 重点类别做强”：

- OCR 最佳验证精确率 `val_exact_acc = 0.8613`
- 5 类检测当前一版评估结果中：
  - `license_plate` 的 `AP50 = 0.9724`
  - 总体 `AP50 = 0.2778`
- 当前车牌类效果最好，行人和信号灯类仍在继续补数据和优化验证集分布

也就是说，这个项目现在已经具备工程演示价值，训练侧仍在继续把 5 类统一检测做得更均衡。

## 数据集与训练来源

### 检测数据

当前 5 类检测数据是混合构建的：

- `BDD100K`
  用于 `vehicle / person / red_light / green_light`
- `CCPD`
  用于 `license_plate` 检测和 OCR
- `Indian plate dataset`
  用于 `license_plate` 检测和 OCR
- `Europe / EU-US plate images`
  用于 `license_plate` 检测和 OCR

### OCR 数据

OCR 当前使用的是混合特殊车牌字符集方案，数据来源包括：

- `CBLPRD`
- `CRPD`
- `CLPD`
- `CCPD`
- `Indian`
- `Europe crop`

现有统计里，OCR 清洗后的训练集规模为：

- 训练样本写入后总数：`102129`
- 验证样本总数：`9859`

## 训练工程

这次已经把训练流程作为独立子项目一并放进仓库：

- `traffic_detect_training/`

这个子项目保留了：

- 5 类检测训练脚本
- LPRNet OCR 训练脚本
- 数据集构建脚本
- 违规规则演示脚本
- 每类 AP 评估脚本
- YOLOv6 训练代码
- 数据集配置和规则配置

也就是说，现在仓库里不仅有板端部署工程，也有一套相对完整的训练与评测流程。

## 仓库结构

- `fpga_project`
  FPGA 工程、相机采集、图像重整形、DDR3、PCIe 逻辑
- `rk3568_project`
  RK3568 PCIe 驱动、NPU 推理程序、HDMI 运行脚本
- `tools/repro_train_convert_pack`
  模型转换、训练整理和 RKNN 部署资料
- `traffic_detect_training`
  检测 / OCR / 规则演示训练子项目

## 代表性文件

- `fpga_project/project/source/top.v`
  FPGA 顶层集成
- `fpga_project/project/source/image_reshap_640.v`
  输入图像统一到 640x640 的重整形模块
- `rk3568_project/driver/pango_pci_driver.c`
  RK3568 侧 PCIe 字符设备驱动
- `rk3568_project/new_add_traffic5/pcie_preview_npu_async.cpp`
  三路输入、NPU、OCR、违规、显示主逻辑
- `rk3568_project/new_add_traffic5/run_pcie_npu_onekey.sh`
  板端一键启动入口
- `traffic_detect_training/run_e2e_demo.py`
  检测 + 车牌 OCR + 颜色输出演示
- `traffic_detect_training/run_e2e_violation_demo.py`
  规则引擎演示
