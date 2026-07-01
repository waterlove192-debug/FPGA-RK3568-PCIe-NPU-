#!/usr/bin/env python3
"""Sequence demo: detection + OCR + simple tracking + rule-based violations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2
from PIL import Image, ImageDraw

from run_e2e_demo import (
    OCRRunner,
    annotate_image,
    check_img_size,
    iter_images,
    load_detector,
    load_font,
    load_yaml,
    non_max_suppression,
    preprocess_bgr,
    rescale_boxes,
    torch,
)
from violation_rules import SimpleTracker, ViolationEngine, load_rule_config

ROOT = Path(__file__).resolve().parent


def match_plate_to_vehicle(plates: List[Dict[str, object]], tracks: List[object]) -> None:
    for track in tracks:
        if track.class_name != "vehicle":
            continue
        best = None
        best_score = 0.0
        tx1, ty1, tx2, ty2 = track.bbox
        for plate in plates:
            px1, py1, px2, py2 = plate["bbox"]
            inter_x1 = max(tx1, px1)
            inter_y1 = max(ty1, py1)
            inter_x2 = min(tx2, px2)
            inter_y2 = min(ty2, py2)
            inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            if inter > best_score:
                best_score = inter
                best = plate
        if best is not None:
            track.plate_text = str(best.get("text", ""))
            track.plate_conf = float(best.get("ocr_conf", 0.0))


def annotate_sequence_frame(image_bgr, detections, tracks, violations, output_path: Path) -> None:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(image_pil)
    font = load_font(size=18)

    colors = {
        "vehicle": (255, 170, 0),
        "person": (0, 200, 255),
        "license_plate": (255, 0, 0),
        "red_light": (255, 0, 0),
        "green_light": (0, 200, 0),
    }
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = colors.get(det["class_name"], (255, 255, 0))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        draw.text((x1 + 2, max(0, y1 - 18)), f"{det['class_name']} {det['conf']:.2f}", fill=color, font=font)
        # Show plate number below the plate box when OCR text is available.
        if det["class_name"] == "license_plate":
            plate_text = str(det.get("text", "")).strip()
            if plate_text:
                draw.text((x1 + 2, min(image_pil.height - 22, y2 + 2)), plate_text, fill=(255, 255, 255), font=font)

    # Keep visualization clean: only object class + confidence on each box.
    # Track IDs and auxiliary track text are intentionally hidden.

    for event in violations:
        x1, y1, x2, y2 = event["bbox"]
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 255), width=3)
        draw.text((x1 + 2, max(0, y1 - 36)), event["violation"], fill=(255, 0, 255), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_pil.save(output_path)


def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    det_model = load_detector(Path(args.det_weights), device)
    stride = int(det_model.stride)
    img_size = check_img_size(args.img_size, stride)
    class_names = load_yaml(args.det_yaml)["names"]
    ocr = OCRRunner(Path(args.ocr_weights), Path(args.ocr_meta), device) if args.enable_ocr else None
    tracker = SimpleTracker(iou_thresh=args.track_iou, max_age=args.track_max_age)
    rules = ViolationEngine(load_rule_config(args.rule_config))

    source = Path(args.source)
    frames = [p for p in iter_images(source) if not args.clip_prefix or p.stem.startswith(args.clip_prefix)]
    frames = sorted(frames)

    output_dir = Path(args.output_dir)
    vis_dir = output_dir / "vis"
    json_dir = output_dir / "json"
    crops_dir = output_dir / "crops"
    vis_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    summary: List[Dict[str, object]] = []
    for frame_idx, image_path in enumerate(frames):
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            continue
        inp = preprocess_bgr(image_bgr, img_size, stride, device)
        with torch.no_grad():
            pred = det_model(inp)
            det = non_max_suppression(pred, args.det_conf, args.det_iou, None, False, max_det=300)[0]

        image_h, image_w = image_bgr.shape[:2]
        detections: List[Dict[str, object]] = []
        plates: List[Dict[str, object]] = []
        if len(det):
            det[:, :4] = rescale_boxes(inp.shape[2:], det[:, :4], (image_h, image_w)).round()
            for row in det.tolist():
                x1, y1, x2, y2, conf, cls_id = row
                cls_id = int(cls_id)
                item = {
                    "bbox": list(map(int, [x1, y1, x2, y2])),
                    "conf": round(float(conf), 4),
                    "class_id": cls_id,
                    "class_name": class_names[cls_id],
                }
                detections.append(item)
                if cls_id == args.plate_class_id and ocr is not None:
                    crop = image_bgr[max(0, int(y1)):max(0, int(y2)), max(0, int(x1)):max(0, int(x2))]
                    if crop.size:
                        ocr_out = ocr.infer(crop)
                        crop_name = f"{image_path.stem}_{len(plates)}{image_path.suffix}"
                        cv2.imwrite(str(crops_dir / crop_name), crop)
                        ocr_conf = round(float(ocr_out["conf"]), 4)
                        item["ocr_conf"] = ocr_conf
                        if ocr_conf >= args.ocr_min_conf:
                            item["text"] = ocr_out["text"]
                        else:
                            item["text"] = ""
                        item["crop_path"] = str((crops_dir / crop_name).resolve())
                        plates.append(item)

        tracks = tracker.update(detections)
        match_plate_to_vehicle(plates, tracks)
        violations = rules.update(tracks, detections, (image_h, image_w))

        annotate_sequence_frame(image_bgr, detections, tracks, violations, vis_dir / image_path.name)
        result = {
            "frame_index": frame_idx,
            "image": str(image_path.resolve()),
            "signal_state": rules.signal_state(detections),
            "detections": detections,
            "tracks": [
                {
                    "track_id": tr.track_id,
                    "class_name": tr.class_name,
                    "bbox": tr.bbox,
                    "plate_text": tr.plate_text,
                    "plate_conf": round(tr.plate_conf, 4),
                    "violations": list(tr.violations),
                }
                for tr in tracks
            ],
            "violations": violations,
        }
        (json_dir / f"{image_path.stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        summary.append(result)

    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"processed_frames={len(summary)}")
    print(f"output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detection + OCR + rule-based violation demo.")
    parser.add_argument("--source", default=str(ROOT / "prepared" / "det_mix" / "images" / "test"))
    parser.add_argument("--clip-prefix", default="")
    parser.add_argument("--output-dir", default=str(ROOT / "outputs" / "demo" / "demo_violation_e2e"))
    parser.add_argument("--det-weights", default=str(ROOT / "runs" / "det" / "yolov6n_full_v2" / "weights" / "best_ckpt.pt"))
    parser.add_argument("--det-yaml", default=str(ROOT / "YOLOv6-main" / "data" / "traffic_mix.yaml"))
    parser.add_argument("--ocr-weights", default=str(ROOT / "runs" / "lprnet_full_ft2" / "best.pt"))
    parser.add_argument("--ocr-meta", default=str(ROOT / "runs" / "lprnet_full_ft2" / "meta.json"))
    parser.add_argument("--rule-config", default=str(ROOT / "configs" / "violation_rules_bdd_demo.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--det-conf", type=float, default=0.45)
    parser.add_argument("--det-iou", type=float, default=0.45)
    parser.add_argument("--plate-class-id", type=int, default=2)
    parser.add_argument("--ocr-min-conf", type=float, default=0.6)
    parser.add_argument("--track-iou", type=float, default=0.2)
    parser.add_argument("--track-max-age", type=int, default=4)
    parser.add_argument("--enable-ocr", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
