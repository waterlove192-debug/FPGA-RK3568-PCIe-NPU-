#!/usr/bin/env python3
import argparse
import os

from rknn.api import RKNN


def parse_args():
    p = argparse.ArgumentParser(description="Convert LPRNet ONNX to RKNN (INT8)")
    p.add_argument("--onnx", required=True, help="Input ONNX path")
    p.add_argument("--output", required=True, help="Output RKNN path")
    p.add_argument("--dataset", required=True, help="Calibration dataset txt")
    p.add_argument("--target", default="rk3568", help="Target platform")
    p.add_argument("--img-h", type=int, default=24, help="OCR input height")
    p.add_argument("--img-w", type=int, default=128, help="OCR input width")
    p.add_argument("--input-name", default="images", help="ONNX input tensor name")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.onnx):
        raise FileNotFoundError(f"ONNX not found: {args.onnx}")
    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset txt not found: {args.dataset}")

    rknn = RKNN(verbose=True)
    try:
        print("[1/4] config")
        rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform=args.target,
            quantized_dtype="asymmetric_quantized-8",
            quantized_algorithm="normal",
            optimization_level=3,
        )

        print("[2/4] load onnx")
        ret = rknn.load_onnx(
            model=args.onnx,
            inputs=[args.input_name],
            input_size_list=[[1, 3, args.img_h, args.img_w]],
        )
        if ret != 0:
            raise RuntimeError(f"load_onnx failed: {ret}")

        print("[3/4] build int8")
        ret = rknn.build(do_quantization=True, dataset=args.dataset)
        if ret != 0:
            raise RuntimeError(f"build failed: {ret}")

        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        print("[4/4] export rknn")
        ret = rknn.export_rknn(args.output)
        if ret != 0:
            raise RuntimeError(f"export_rknn failed: {ret}")

        size_mb = os.path.getsize(args.output) / (1024 * 1024)
        print(f"RKNN saved: {args.output} ({size_mb:.2f} MB)")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
