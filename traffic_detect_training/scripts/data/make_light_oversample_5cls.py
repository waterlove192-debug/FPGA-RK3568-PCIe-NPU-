#!/usr/bin/env python3
"""Oversample red/green-light-containing images in a 5-class YOLO dataset.

The source dataset must be fully 5-class labeled:
  0 vehicle, 1 person, 2 license_plate, 3 red_light, 4 green_light
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List


DETECT_NAMES = ["vehicle", "person", "license_plate", "red_light", "green_light"]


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


def has_light_label(label_path: Path) -> bool:
    if not label_path.exists():
        return False
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        t = raw.strip().split()
        if not t:
            continue
        if t[0] in ("3", "4"):
            return True
    return False


def copy_base_split(src_det: Path, out_det: Path, split: str) -> Dict[str, int]:
    img_src = src_det / "images" / split
    lbl_src = src_det / "labels" / split
    img_dst = out_det / "images" / split
    lbl_dst = out_det / "labels" / split
    ensure_dir(img_dst)
    ensure_dir(lbl_dst)

    images = iter_files(img_src)
    for img in images:
        link_or_copy(img, img_dst / img.name)
        lbl = lbl_src / f"{img.stem}.txt"
        if lbl.exists():
            link_or_copy(lbl, lbl_dst / lbl.name)

    return {"images": len(images), "labels": len(iter_files(lbl_src))}


def oversample_light_split(
    src_det: Path,
    out_det: Path,
    split: str,
    extra_ratio: float,
    seed: int,
) -> Dict[str, int]:
    img_src = src_det / "images" / split
    lbl_src = src_det / "labels" / split
    img_dst = out_det / "images" / split
    lbl_dst = out_det / "labels" / split
    ensure_dir(img_dst)
    ensure_dir(lbl_dst)

    light_imgs: List[Path] = []
    for img in iter_files(img_src):
        lbl = lbl_src / f"{img.stem}.txt"
        if has_light_label(lbl):
            light_imgs.append(img)

    if not light_imgs or extra_ratio <= 0:
        return {"light_base_images": len(light_imgs), "added_images": 0}

    rng = random.Random(seed)
    k = int(len(light_imgs) * extra_ratio)
    if k <= 0:
        return {"light_base_images": len(light_imgs), "added_images": 0}

    selected = [rng.choice(light_imgs) for _ in range(k)]
    for i, img in enumerate(selected):
        src_lbl = lbl_src / f"{img.stem}.txt"
        if not src_lbl.exists():
            continue
        new_stem = f"{img.stem}__lsup{i:05d}"
        new_img = img_dst / f"{new_stem}{img.suffix}"
        new_lbl = lbl_dst / f"{new_stem}.txt"
        link_or_copy(img, new_img)
        link_or_copy(src_lbl, new_lbl)

    return {"light_base_images": len(light_imgs), "added_images": k}


def count_boxes(label_dir: Path) -> Dict[str, int]:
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


def write_yaml(out_root: Path) -> Path:
    yaml_path = out_root / "traffic_5cls_yolov5.yaml"
    train = (out_root / "det_mix" / "images" / "train").resolve().as_posix()
    val = (out_root / "det_mix" / "images" / "val").resolve().as_posix()
    test = (out_root / "det_mix" / "images" / "test").resolve().as_posix()
    text = (
        f"train: {train}\n"
        f"val: {val}\n"
        f"test: {test}\n"
        f"nc: {len(DETECT_NAMES)}\n"
        "names:\n"
        + "".join([f"  - {name}\n" for name in DETECT_NAMES])
    )
    yaml_path.write_text(text, encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Oversample light-containing images in 5cls dataset.")
    parser.add_argument("--src-root", required=True, help="Source root containing det_mix.")
    parser.add_argument("--out-root", required=True, help="Output root.")
    parser.add_argument("--extra-train-ratio", type=float, default=0.5, help="Add ratio for train light images.")
    parser.add_argument("--extra-val-ratio", type=float, default=0.2, help="Add ratio for val light images.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src_root = Path(args.src_root).resolve()
    out_root = Path(args.out_root).resolve()
    src_det = src_root / "det_mix"
    out_det = out_root / "det_mix"

    for split in ("train", "val", "test"):
        ensure_dir(out_det / "images" / split)
        ensure_dir(out_det / "labels" / split)

    base = {
        "train": copy_base_split(src_det, out_det, "train"),
        "val": copy_base_split(src_det, out_det, "val"),
        "test": copy_base_split(src_det, out_det, "test"),
    }
    add = {
        "train": oversample_light_split(src_det, out_det, "train", args.extra_train_ratio, args.seed),
        "val": oversample_light_split(src_det, out_det, "val", args.extra_val_ratio, args.seed + 1),
    }
    yaml_path = write_yaml(out_root)

    totals = {}
    for split in ("train", "val", "test"):
        img_n = len(iter_files(out_det / "images" / split))
        lbl_n = len(iter_files(out_det / "labels" / split))
        boxes = count_boxes(out_det / "labels" / split)
        totals[split] = {"images": img_n, "labels": lbl_n, **boxes}

    report = {
        "src_root": str(src_root),
        "out_root": str(out_root),
        "extra_train_ratio": args.extra_train_ratio,
        "extra_val_ratio": args.extra_val_ratio,
        "base": base,
        "added": add,
        "totals": totals,
        "yaml": str(yaml_path),
    }
    (out_root / "light_oversample_stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(add, ensure_ascii=False))
    print(f"train_images={totals['train']['images']} val_images={totals['val']['images']} test_images={totals['test']['images']}")
    print(f"train_red={totals['train']['red_boxes']} train_green={totals['train']['green_boxes']}")
    print(f"val_red={totals['val']['red_boxes']} val_green={totals['val']['green_boxes']}")
    print(f"yaml={yaml_path}")


if __name__ == "__main__":
    main()

