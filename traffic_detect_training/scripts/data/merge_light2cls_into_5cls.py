#!/usr/bin/env python3
"""Merge traffic-light 2-class dataset into a 5-class detection dataset.

Base classes (5cls):
  0 vehicle, 1 person, 2 license_plate, 3 red_light, 4 green_light

Light dataset classes (2cls):
  0 red_light -> 3
  1 green_light -> 4
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


DETECT_NAMES = ["vehicle", "person", "license_plate", "red_light", "green_light"]
LIGHT_TO_5CLS = {0: 3, 1: 4}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def iter_files(path: Path) -> List[Path]:
    if not path.exists():
        return []
    return sorted([p for p in path.iterdir() if p.is_file()])


def remap_light_label(label_path: Path) -> List[str]:
    lines: List[str] = []
    if not label_path.exists():
        return lines
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_old = int(float(parts[0]))
        except ValueError:
            continue
        if cls_old not in LIGHT_TO_5CLS:
            continue
        cls_new = LIGHT_TO_5CLS[cls_old]
        lines.append(" ".join([str(cls_new), *parts[1:5]]))
    return lines


def write_yolov5_yaml(output_root: Path) -> Path:
    yaml_path = output_root / "traffic_5cls_yolov5.yaml"
    train_path = (output_root / "det_mix" / "images" / "train").resolve().as_posix()
    val_path = (output_root / "det_mix" / "images" / "val").resolve().as_posix()
    test_path = (output_root / "det_mix" / "images" / "test").resolve().as_posix()
    text = (
        f"train: {train_path}\n"
        f"val: {val_path}\n"
        f"test: {test_path}\n"
        f"nc: {len(DETECT_NAMES)}\n"
        "names:\n"
        + "".join([f"  - {name}\n" for name in DETECT_NAMES])
    )
    yaml_path.write_text(text, encoding="utf-8")
    return yaml_path


def copy_base_dataset(base_det: Path, out_det: Path, split: str) -> Tuple[int, int]:
    img_src = base_det / "images" / split
    lbl_src = base_det / "labels" / split
    img_dst = out_det / "images" / split
    lbl_dst = out_det / "labels" / split
    ensure_dir(img_dst)
    ensure_dir(lbl_dst)

    copied_img = 0
    copied_lbl = 0
    for img in iter_files(img_src):
        link_or_copy(img, img_dst / img.name)
        copied_img += 1
        lbl = lbl_src / f"{img.stem}.txt"
        if lbl.exists():
            link_or_copy(lbl, lbl_dst / lbl.name)
            copied_lbl += 1
    return copied_img, copied_lbl


def add_light_dataset(
    light_root: Path,
    out_det: Path,
    split: str,
    max_items: int,
    seed: int,
) -> Dict[str, int]:
    img_src = light_root / "images" / split
    lbl_src = light_root / "labels" / split
    img_dst = out_det / "images" / split
    lbl_dst = out_det / "labels" / split
    ensure_dir(img_dst)
    ensure_dir(lbl_dst)

    images = iter_files(img_src)
    rng = random.Random(seed)
    rng.shuffle(images)
    if max_items > 0:
        images = images[:max_items]

    used = 0
    red_boxes = 0
    green_boxes = 0
    for img in images:
        src_lbl = lbl_src / f"{img.stem}.txt"
        lines = remap_light_label(src_lbl)
        if not lines:
            continue

        out_name = f"l2c_{img.name}"
        out_lbl = f"l2c_{img.stem}.txt"

        link_or_copy(img, img_dst / out_name)
        (lbl_dst / out_lbl).write_text("\n".join(lines) + "\n", encoding="utf-8")
        used += 1

        for line in lines:
            cls_id = int(line.split()[0])
            if cls_id == 3:
                red_boxes += 1
            elif cls_id == 4:
                green_boxes += 1

    return {"images": used, "red_boxes": red_boxes, "green_boxes": green_boxes}


def count_class_boxes(label_dir: Path) -> Dict[str, int]:
    out = {"red_boxes": 0, "green_boxes": 0}
    for lbl in iter_files(label_dir):
        for raw in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
            t = raw.strip().split()
            if not t:
                continue
            if t[0] == "3":
                out["red_boxes"] += 1
            elif t[0] == "4":
                out["green_boxes"] += 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge light2cls into 5cls dataset for fine-tuning.")
    parser.add_argument("--base-root", required=True, help="5-class dataset root (contains det_mix).")
    parser.add_argument("--light-root", required=True, help="2-class light dataset root.")
    parser.add_argument("--out-root", required=True, help="Output merged dataset root.")
    parser.add_argument("--max-light-train", type=int, default=2000, help="Max light images to add into train.")
    parser.add_argument("--max-light-val", type=int, default=201, help="Max light images to add into val.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_root = Path(args.base_root).resolve()
    light_root = Path(args.light_root).resolve()
    out_root = Path(args.out_root).resolve()
    base_det = base_root / "det_mix"
    out_det = out_root / "det_mix"

    for split in ("train", "val", "test"):
        ensure_dir(out_det / "images" / split)
        ensure_dir(out_det / "labels" / split)

    base_stats: Dict[str, Dict[str, int]] = {}
    for split in ("train", "val", "test"):
        c_img, c_lbl = copy_base_dataset(base_det, out_det, split)
        base_stats[split] = {"base_images": c_img, "base_labels": c_lbl}

    light_train = add_light_dataset(light_root, out_det, "train", args.max_light_train, args.seed)
    light_val = add_light_dataset(light_root, out_det, "val", args.max_light_val, args.seed + 1)

    yaml_path = write_yolov5_yaml(out_root)

    totals = {}
    for split in ("train", "val", "test"):
        img_n = len(iter_files(out_det / "images" / split))
        lbl_n = len(iter_files(out_det / "labels" / split))
        cls_counts = count_class_boxes(out_det / "labels" / split)
        totals[split] = {
            "images": img_n,
            "labels": lbl_n,
            **cls_counts,
        }

    report = {
        "base_root": str(base_root),
        "light_root": str(light_root),
        "out_root": str(out_root),
        "added_light": {"train": light_train, "val": light_val},
        "base_copied": base_stats,
        "totals": totals,
        "yaml": str(yaml_path),
    }
    (out_root / "merge_light2cls_stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report["added_light"], ensure_ascii=False))
    print(f"train_images={totals['train']['images']} val_images={totals['val']['images']} test_images={totals['test']['images']}")
    print(f"train_red={totals['train']['red_boxes']} train_green={totals['train']['green_boxes']}")
    print(f"val_red={totals['val']['red_boxes']} val_green={totals['val']['green_boxes']}")
    print(f"yaml={yaml_path}")


if __name__ == "__main__":
    main()

