#!/usr/bin/env python3
"""End-to-end plate demo: detect plate boxes, crop, OCR, and save results."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
YOLOV6_ROOT = ROOT / "YOLOv6-main"
DEFAULT_DEMO_INPUTS = ROOT / "assets" / "demo_inputs"
DEFAULT_DEMO_OUTPUT = ROOT / "outputs" / "demo" / "demo_e2e"
if str(YOLOV6_ROOT) not in sys.path:
    sys.path.append(str(YOLOV6_ROOT))
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from train_lprnet import LPROCRNet, ctc_decode  # noqa: E402
from yolov6.data.data_augment import letterbox  # noqa: E402
from yolov6.layers.common import DetectBackend, RepVGGBlock  # noqa: E402
from yolov6.utils.nms import non_max_suppression  # noqa: E402
from yolov6.utils.events import load_yaml  # noqa: E402


def load_font(size: int = 20) -> ImageFont.FreeTypeFont:
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def sanitize_plate_text(text: str) -> str:
    text = str(text).strip().upper()
    if not text:
        return ""
    # Keep plate-like content while preserving Chinese prefix and special suffix chars.
    special_tail = "\u8b66\u5b66\u6302\u6e2f\u6fb3\u4f7f\u9886"
    province_match = re.search(r"[\u4E00-\u9FFF]", text)
    alnum = "".join(re.findall(r"[A-Z0-9]+", text))
    tails = "".join(ch for ch in text if ch in special_tail)

    # Correct common OCR confusion in second plate char (must be alphabet).
    digit_to_alpha = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
    if alnum:
        chars = list(alnum)
        if chars and chars[0] in digit_to_alpha:
            chars[0] = digit_to_alpha[chars[0]]
        alnum = "".join(chars)

    if province_match:
        return f"{province_match.group(0)}{alnum}{tails}"
    if alnum or tails:
        return f"{alnum}{tails}"
    return ""


def estimate_plate_color(crop_bgr: np.ndarray) -> str:
    """Estimate plate color from crop pixels (blue/yellow/green/white/black)."""
    if crop_bgr is None or crop_bgr.size == 0:
        return "unknown"
    if crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 8:
        return "unknown"

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    total = float(hsv.shape[0] * hsv.shape[1])
    if total <= 1:
        return "unknown"

    masks = {
        "blue": cv2.inRange(hsv, (90, 70, 45), (140, 255, 255)),
        "yellow": cv2.inRange(hsv, (15, 90, 90), (40, 255, 255)),
        "green": cv2.inRange(hsv, (35, 70, 50), (95, 255, 255)),
        "white": cv2.inRange(hsv, (0, 0, 170), (180, 65, 255)),
        "black": cv2.inRange(hsv, (0, 0, 0), (180, 80, 60)),
    }
    ratios = {k: float((m > 0).sum()) / total for k, m in masks.items()}
    color, score = max(ratios.items(), key=lambda kv: kv[1])
    if score < 0.08:
        return "unknown"
    return color


def plate_color_to_zh(color: str) -> str:
    return {
        "blue": "蓝牌",
        "yellow": "黄牌",
        "green": "绿牌",
        "white": "白牌",
        "black": "黑牌",
    }.get(color, "未知色牌")


def is_new_energy_plate_text(text: str) -> bool:
    t = str(text).strip().upper()
    if not t:
        return False
    # Common CN NEV formats:
    # small: 省 + 字母 + [D/F] + 5位
    # large: 省 + 字母 + 5位 + [D/F]
    pat_small = re.compile(r"^[\u4E00-\u9FFF][A-Z][DF][A-Z0-9]{5}$")
    pat_large = re.compile(r"^[\u4E00-\u9FFF][A-Z][A-Z0-9]{5}[DF]$")
    return bool(pat_small.match(t) or pat_large.match(t))


def refine_plate_color_by_text(color: str, text: str) -> str:
    # If OCR text strongly indicates NEV plate, correct ambiguous white/unknown to green.
    if is_new_energy_plate_text(text) and color in {"white", "unknown", "blue", "black"}:
        return "green"
    return color


def switch_model_to_deploy(model: torch.nn.Module) -> None:
    for layer in model.modules():
        if isinstance(layer, RepVGGBlock):
            layer.switch_to_deploy()
        elif isinstance(layer, torch.nn.Upsample) and not hasattr(layer, "recompute_scale_factor"):
            layer.recompute_scale_factor = None


def check_img_size(img_size: int, stride: int) -> List[int]:
    new_size = int(np.ceil(img_size / stride) * stride)
    return [new_size, new_size]


def preprocess_bgr(image_bgr: np.ndarray, img_size: Sequence[int], stride: int, device: torch.device) -> torch.Tensor:
    resized = letterbox(image_bgr, img_size, stride=stride)[0]
    resized = resized.transpose((2, 0, 1))[::-1]
    resized = np.ascontiguousarray(resized)
    tensor = torch.from_numpy(resized).float().to(device) / 255.0
    return tensor.unsqueeze(0)


def rescale_boxes(input_shape: Sequence[int], boxes: torch.Tensor, target_shape: Sequence[int]) -> torch.Tensor:
    ratio = min(input_shape[0] / target_shape[0], input_shape[1] / target_shape[1])
    pad = (
        (input_shape[1] - target_shape[1] * ratio) / 2,
        (input_shape[0] - target_shape[0] * ratio) / 2,
    )
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes[:, :4] /= ratio
    boxes[:, 0].clamp_(0, target_shape[1])
    boxes[:, 1].clamp_(0, target_shape[0])
    boxes[:, 2].clamp_(0, target_shape[1])
    boxes[:, 3].clamp_(0, target_shape[0])
    return boxes


def load_detector(weights: Path, device: torch.device) -> DetectBackend:
    backend = DetectBackend(str(weights), device=device)
    switch_model_to_deploy(backend.model)
    backend.model.eval()
    return backend


class OCRRunner:
    def __init__(self, weights: Path, meta_path: Path, device: torch.device) -> None:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.charset = meta["charset"]
        self.idx_to_char = ["<blank>"] + self.charset
        self.blank_idx = 0
        self.device = device
        self.img_h = int(meta["img_h"])
        self.img_w = int(meta["img_w"])
        self.tf = transforms.Compose(
            [
                transforms.Resize((self.img_h, self.img_w)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        ckpt = torch.load(weights, map_location=device)
        self.model = LPROCRNet(num_classes=len(self.idx_to_char), rnn_hidden=256).to(device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    def infer(self, crop_bgr: np.ndarray) -> Dict[str, object]:
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(crop_rgb)
        x = self.tf(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            text = sanitize_plate_text(ctc_decode(logits, self.idx_to_char, blank=self.blank_idx)[0])
            probs = logits.softmax(dim=2).max(dim=2).values.squeeze(1)
            conf = float(probs.mean().item())
        return {"text": text, "conf": conf}


def iter_images(source: Path) -> List[Path]:
    if source.is_file():
        return [source]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([p for p in source.iterdir() if p.is_file() and p.suffix.lower() in exts])


def annotate_image(image_bgr: np.ndarray, plates: List[Dict[str, object]], output_path: Path) -> None:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(image_pil)
    font = load_font(size=20)
    for plate in plates:
        x1, y1, x2, y2 = plate["bbox"]
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)
        text_parts = [
            str(plate.get("plate_color_zh", "")).strip(),
            str(plate.get("text", "")).strip(),
            f"{float(plate.get('ocr_conf', 0.0)):.2f}",
        ]
        text = " ".join([t for t in text_parts if t])
        top = max(0, y1 - 26)
        draw.rectangle((x1, top, min(x2 + 180, image_pil.width - 1), y1), fill=(255, 0, 0))
        draw.text((x1 + 2, top + 2), text, fill=(255, 255, 255), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_pil.save(output_path)


def run(args: argparse.Namespace) -> None:
    source = Path(args.source)
    output_dir = Path(args.output_dir)
    crops_dir = output_dir / "crops"
    json_dir = output_dir / "json"
    vis_dir = output_dir / "vis"
    for path in (crops_dir, json_dir, vis_dir):
        path.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    det_model = load_detector(Path(args.det_weights), device)
    stride = int(det_model.stride)
    img_size = check_img_size(args.img_size, stride)
    data_yaml = load_yaml(args.det_yaml)
    class_names = data_yaml["names"]
    ocr = OCRRunner(Path(args.ocr_weights), Path(args.ocr_meta), device)

    if device.type != "cpu":
        warmup = torch.zeros(1, 3, *img_size).to(device)
        det_model(warmup)

    all_results: List[Dict[str, object]] = []

    for image_path in iter_images(source):
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            continue

        inp = preprocess_bgr(image_bgr, img_size, stride, device)
        with torch.no_grad():
            pred = det_model(inp)
            det = non_max_suppression(pred, args.det_conf, args.det_iou, None, False, max_det=1000)[0]

        image_h, image_w = image_bgr.shape[:2]
        plate_results: List[Dict[str, object]] = []
        if len(det):
            det[:, :4] = rescale_boxes(inp.shape[2:], det[:, :4], (image_h, image_w)).round()
            for row in det.tolist():
                x1, y1, x2, y2, conf, cls_id = row
                cls_id = int(cls_id)
                if cls_id != args.plate_class_id:
                    continue
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                crop = image_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if crop.size == 0:
                    continue
                ocr_out = ocr.infer(crop)
                crop_name = f"{image_path.stem}_{len(plate_results)}{image_path.suffix}"
                cv2.imwrite(str(crops_dir / crop_name), crop)
                ocr_conf = round(float(ocr_out["conf"]), 4)
                text_out = ocr_out["text"] if ocr_conf >= args.ocr_min_conf else ""
                plate_color = estimate_plate_color(crop)
                plate_color = refine_plate_color_by_text(plate_color, ocr_out["text"])
                plate_color_zh = plate_color_to_zh(plate_color)
                plate_results.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "det_conf": round(float(conf), 4),
                        "class_id": cls_id,
                        "class_name": class_names[cls_id],
                        "text": text_out,
                        "text_raw": ocr_out["text"],
                        "ocr_conf": ocr_conf,
                        "plate_color": plate_color,
                        "plate_color_zh": plate_color_zh,
                        "crop_path": str((crops_dir / crop_name).resolve()),
                    }
                )

        annotate_image(image_bgr, plate_results, vis_dir / image_path.name)
        result = {
            "image": str(image_path.resolve()),
            "num_plates": len(plate_results),
            "plates": plate_results,
        }
        (json_dir / f"{image_path.stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        all_results.append(result)

    (output_dir / "summary.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"processed_images={len(all_results)}")
    print(f"output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end detection + OCR demo.")
    parser.add_argument("--source", default=str(DEFAULT_DEMO_INPUTS))
    parser.add_argument("--output-dir", default=str(DEFAULT_DEMO_OUTPUT))
    parser.add_argument("--det-weights", default=str(ROOT / "runs" / "det" / "yolov6n_quick_v2" / "weights" / "best_ckpt.pt"))
    parser.add_argument("--det-yaml", default=str(ROOT / "prepared_quick" / "traffic_mix_quick.yaml"))
    parser.add_argument("--ocr-weights", default=str(ROOT / "runs" / "lprnet_quick_v2" / "best.pt"))
    parser.add_argument("--ocr-meta", default=str(ROOT / "runs" / "lprnet_quick_v2" / "meta.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--det-iou", type=float, default=0.45)
    parser.add_argument("--plate-class-id", type=int, default=2)
    parser.add_argument("--ocr-min-conf", type=float, default=0.6)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
