#!/usr/bin/env python3
"""Generate overall/per-class AP report from YOLOv6 eval predictions."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import yaml


def find_latest_run(det_root: Path) -> Path:
    runs = [p for p in det_root.iterdir() if p.is_dir()]
    if not runs:
        raise FileNotFoundError(f"No run dirs found under: {det_root}")
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0]


def resolve_annotations(run_dir: Path, ann_path: str) -> Path:
    if ann_path:
        p = Path(ann_path)
        if not p.exists():
            raise FileNotFoundError(f"annotations not found: {p}")
        return p

    args_yaml = run_dir / "args.yaml"
    if not args_yaml.exists():
        raise FileNotFoundError(f"args.yaml missing: {args_yaml}")

    cfg = yaml.safe_load(args_yaml.read_text(encoding="utf-8"))
    data_path = Path(str(cfg["data_path"]))
    if not data_path.is_absolute():
        data_path = (run_dir.parent.parent.parent / "YOLOv6-main" / data_path).resolve()
    data_cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    val_images = Path(str(data_cfg["val"]))
    ann = val_images.parent.parent / "annotations" / "instances_val.json"
    if not ann.exists():
        raise FileNotFoundError(f"Auto annotations not found: {ann}")
    return ann


def evaluate(coco_gt: COCO, pred_json: Path, cat_ids: List[int] | None = None) -> Dict[str, float]:
    coco_dt = coco_gt.loadRes(str(pred_json))
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    if cat_ids is not None:
        ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    precision = ev.eval["precision"]  # [T, R, K, A, M]
    recall = ev.eval["recall"]  # [T, K, A, M]

    def _mean_valid(arr):
        arr = arr[arr > -1]
        if arr.size == 0:
            return 0.0
        return float(arr.mean())

    # area=all -> A index 0 ; maxDets=100 -> M index 2
    # K dimension: one class when cat_ids is set, all classes otherwise.
    ap50_95 = _mean_valid(precision[:, :, :, 0, 2])
    ap50 = _mean_valid(precision[0, :, :, 0, 2])
    ap75 = _mean_valid(precision[5, :, :, 0, 2]) if precision.shape[0] > 5 else 0.0
    ar1 = _mean_valid(recall[:, :, 0, 0])
    ar10 = _mean_valid(recall[:, :, 0, 1]) if recall.shape[3] > 1 else 0.0
    ar100 = _mean_valid(recall[:, :, 0, 2]) if recall.shape[3] > 2 else 0.0

    return {
        "ap50_95": ap50_95,
        "ap50": ap50,
        "ap75": ap75,
        "ar1": ar1,
        "ar10": ar10,
        "ar100": ar100,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Report per-class AP from YOLOv6 predictions.json")
    parser.add_argument("--run-dir", type=str, default="", help="e.g. G:/traffic_detect/runs/det/xxx ; empty = latest")
    parser.add_argument("--det-root", type=str, default="G:/traffic_detect/runs/det")
    parser.add_argument("--pred-json", type=str, default="", help="explicit predictions.json path")
    parser.add_argument("--ann-json", type=str, default="", help="explicit instances_val.json path")
    parser.add_argument("--out-dir", type=str, default="", help="default: <run-dir>/reports")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else find_latest_run(Path(args.det_root))
    if not run_dir.exists():
        raise FileNotFoundError(f"run dir not found: {run_dir}")

    if args.pred_json:
        pred_json = Path(args.pred_json)
    else:
        direct = run_dir / "predictions.json"
        if direct.exists():
            pred_json = direct
        else:
            cands = sorted(run_dir.rglob("predictions.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not cands:
                raise FileNotFoundError(f"predictions.json not found under: {run_dir}")
            pred_json = cands[0]

    ann_json = resolve_annotations(run_dir, args.ann_json)
    out_dir = Path(args.out_dir) if args.out_dir else (run_dir / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    coco_gt = COCO(str(ann_json))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cats = sorted(cats, key=lambda x: x["id"])

    overall = evaluate(coco_gt, pred_json, None)
    per_class = []
    for cat in cats:
        r = evaluate(coco_gt, pred_json, [cat["id"]])
        r["cat_id"] = int(cat["id"])
        r["name"] = str(cat["name"])
        per_class.append(r)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "pred_json": str(pred_json),
        "ann_json": str(ann_json),
        "overall": overall,
        "per_class": per_class,
    }

    json_path = out_dir / "per_class_ap_report.json"
    csv_path = out_dir / "per_class_ap_report.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "cat_id", "ap50_95", "ap50", "ap75", "ar1", "ar10", "ar100"])
        for row in per_class:
            w.writerow(
                [
                    row["name"],
                    row["cat_id"],
                    f"{row['ap50_95']:.6f}",
                    f"{row['ap50']:.6f}",
                    f"{row['ap75']:.6f}",
                    f"{row['ar1']:.6f}",
                    f"{row['ar10']:.6f}",
                    f"{row['ar100']:.6f}",
                ]
            )

    print("== Overall ==")
    print(f"mAP50-95: {overall['ap50_95']:.4f}")
    print(f"mAP50:    {overall['ap50']:.4f}")
    print("== Per Class (AP50 / AP50-95) ==")
    for row in per_class:
        print(f"{row['name']:<14} AP50={row['ap50']:.4f}  AP50-95={row['ap50_95']:.4f}")
    print(f"\nSaved:\n- {json_path}\n- {csv_path}")


if __name__ == "__main__":
    main()
