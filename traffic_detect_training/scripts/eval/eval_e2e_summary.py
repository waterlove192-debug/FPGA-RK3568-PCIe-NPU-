#!/usr/bin/env python3
"""Evaluate end-to-end summary outputs for plate detection + OCR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2


def iou_xyxy(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def normalize_text(s: str) -> str:
    return "".join(str(s).strip().upper().split())


def load_manifest_map(manifest_path: Optional[Path]) -> Dict[str, str]:
    if not manifest_path or not manifest_path.exists():
        return {}
    m: Dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        rel, txt = parts[0], parts[1]
        stem = Path(rel).stem
        m[stem] = txt
    return m


def load_gt_boxes(label_file: Path, image_file: Path, class_id: int) -> List[List[float]]:
    if not label_file.exists():
        return []
    img = cv2.imread(str(image_file))
    if img is None:
        return []
    h, w = img.shape[:2]
    out: List[List[float]] = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        ps = line.strip().split()
        if len(ps) != 5:
            continue
        cid = int(float(ps[0]))
        if cid != class_id:
            continue
        xc, yc, bw, bh = map(float, ps[1:])
        x1 = (xc - bw / 2.0) * w
        y1 = (yc - bh / 2.0) * h
        x2 = (xc + bw / 2.0) * w
        y2 = (yc + bh / 2.0) * h
        out.append([x1, y1, x2, y2])
    return out


def source_key(stem: str) -> str:
    return stem.split("_")[0] if "_" in stem else "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, type=Path)
    ap.add_argument("--label-dir", required=True, type=Path)
    ap.add_argument("--plate-class-id", type=int, default=2)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--save-json", type=Path, default=None)
    args = ap.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    gt_text_map = load_manifest_map(args.manifest)

    total_images = 0
    total_pred_plates = 0
    img_with_pred_plate = 0
    img_with_gt_plate = 0
    tp = fp = fn = 0
    det_conf_sum = 0.0
    ocr_conf_sum = 0.0
    det_conf_n = 0
    ocr_conf_n = 0

    gt_text_n = 0
    ocr_exact_on_all = 0
    ocr_detected_n = 0
    ocr_exact_on_detected = 0

    per_src: Dict[str, Dict[str, int]] = {}

    for item in summary:
        total_images += 1
        img_path = Path(item["image"])
        stem = img_path.stem
        src = source_key(stem)
        if src not in per_src:
            per_src[src] = {"images": 0, "gt_img": 0, "pred_img": 0}
        per_src[src]["images"] += 1

        label_file = args.label_dir / f"{stem}.txt"
        gt_boxes = load_gt_boxes(label_file, img_path, args.plate_class_id)
        pred_boxes = [p["bbox"] for p in item.get("plates", [])]

        if gt_boxes:
            img_with_gt_plate += 1
            per_src[src]["gt_img"] += 1
        if pred_boxes:
            img_with_pred_plate += 1
            per_src[src]["pred_img"] += 1

        total_pred_plates += len(pred_boxes)
        for p in item.get("plates", []):
            det_conf_sum += float(p.get("det_conf", 0.0))
            ocr_conf_sum += float(p.get("ocr_conf", 0.0))
            det_conf_n += 1
            ocr_conf_n += 1

        matched_gt = set()
        for pb in pred_boxes:
            best_iou = 0.0
            best_j = -1
            for j, gb in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                v = iou_xyxy(list(map(float, pb)), gb)
                if v > best_iou:
                    best_iou = v
                    best_j = j
            if best_iou >= args.iou and best_j >= 0:
                tp += 1
                matched_gt.add(best_j)
            else:
                fp += 1
        fn += max(0, len(gt_boxes) - len(matched_gt))

        gt_text = gt_text_map.get(stem)
        if gt_text is not None:
            gt_text_n += 1
            gt_norm = normalize_text(gt_text)
            if pred_boxes:
                best_pred = max(item["plates"], key=lambda x: float(x.get("det_conf", 0.0)))
                pred_norm = normalize_text(str(best_pred.get("text", "")))
                ocr_detected_n += 1
                if pred_norm == gt_norm:
                    ocr_exact_on_detected += 1
                    ocr_exact_on_all += 1
            # no pred -> counted as wrong in on_all

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    out = {
        "total_images": total_images,
        "images_with_gt_plate": img_with_gt_plate,
        "images_with_pred_plate": img_with_pred_plate,
        "total_pred_plates": total_pred_plates,
        "plate_det_tp": tp,
        "plate_det_fp": fp,
        "plate_det_fn": fn,
        "plate_precision_iou50": round(precision, 4),
        "plate_recall_iou50": round(recall, 4),
        "plate_f1_iou50": round(f1, 4),
        "mean_det_conf": round(det_conf_sum / det_conf_n, 4) if det_conf_n else 0.0,
        "mean_ocr_conf": round(ocr_conf_sum / ocr_conf_n, 4) if ocr_conf_n else 0.0,
        "ocr_gt_text_images": gt_text_n,
        "ocr_detected_images_with_gt_text": ocr_detected_n,
        "ocr_exact_acc_on_detected": round(ocr_exact_on_detected / ocr_detected_n, 4) if ocr_detected_n else 0.0,
        "ocr_exact_acc_on_all_gt_text": round(ocr_exact_on_all / gt_text_n, 4) if gt_text_n else 0.0,
        "per_source_image_stats": per_src,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

