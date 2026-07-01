# FPGA-RK3568-PCIe-NPU-

FPGA + RK3568 + NPU traffic detection project. The repository contains the FPGA image acquisition and PCIe transport logic, the RK3568-side PCIe driver and inference application, and the training / model conversion toolkit used for the traffic-sign and license-plate pipeline.

## Project Overview

This project builds a complete edge-side traffic perception chain:

1. FPGA captures image data from the camera side and performs on-board buffering / reshaping.
2. Image data is transmitted to the RK3568 through PCIe DMA.
3. RK3568 loads the PCIe driver, receives frames, and runs NPU inference.
4. The software side supports traffic-target detection together with OCR-related model preparation and deployment tooling.

## Pipeline Architecture

The main data path is:

`OV5640 / image input -> FPGA capture logic -> DDR3 / FIFO / reshape -> PCIe DMA -> RK3568 driver -> RK3568 application -> NPU inference / display`

From the current repository layout, the work is split into three layers:

- FPGA layer: camera timing, image capture, reshape, buffering, and PCIe DMA transport.
- Embedded software layer: RK3568 PCIe kernel driver, user-space acquisition / inference app, and runtime scripts.
- Model toolchain layer: training configs, ONNX-to-RKNN conversion scripts, and reproduction notes.

## Repository Layout

### `fpga_project`

FPGA-side project files and source logic.

- `project/source/top.v`: FPGA top-level integration entry.
- `project/source/ov5640/`: OV5640 camera configuration and data-capture modules.
- `project/source/image_reshap_640.v`: image reshape / format handling logic.
- `project/source/pcie/`: PCIe DMA transport modules and related FIFO / RAM blocks.
- `project/ipcore/`: generated FPGA IP blocks such as DDR3, FIFO, PCIe, and PLL resources.
- `project/project.pds` / `project/project.fdc`: FPGA project and constraint files.

### `rk3568_project`

RK3568-side driver, application, and deployment scripts.

- `driver/pango_pci_driver.c`: PCIe kernel driver source.
- `driver/id_config.h`: device / ID-related configuration.
- `app_pcie/sources/main.cpp`: user-space PCIe application entry.
- `app_pcie/includes/`: headers for DMA read, RKNN, and YOLO-related integration.
- `new_add_traffic5/`: newer runtime scripts and application variants for display + NPU flow.
- `run_app.sh` and project shell scripts: convenient launch / integration helpers.

### `tools`

Training, conversion, and reproduction materials.

- `repro_train_convert_pack/train_scripts/`: training launch scripts for detection and OCR models.
- `repro_train_convert_pack/convert_job_20260327/`: ONNX to RKNN conversion workflow and dataset lists.
- `repro_train_convert_pack/dataset_configs/`: dataset and charset configuration files.
- `repro_train_convert_pack/BEST_PATHS.md` and `README_复现说明.md`: reproduction notes and path records.

## What This Repository Focuses On

This repository mainly preserves:

- FPGA source and project structure for image capture and PCIe transport.
- RK3568 driver and application code for PCIe frame reception and NPU-side processing.
- Training / conversion scripts needed to reproduce the deployment workflow.

The repository intentionally excludes large generated artifacts and local temporary files where possible, so it stays suitable for source management and collaboration.

## Notes

- Large model weights and converted deployment binaries are not kept in the current GitHub publishing version.
- Local backup files, intermediate logs, and build artifacts are ignored by `.gitignore`.
- If you want to restore private weights or deployment binaries later, it is better to distribute them separately from the source repository.
