#!/usr/bin/env python3
"""Merge folder-classified traffic-light crops into YOLO detection train split.

Expected input layout:
  <light-root>/
    red/*.jpg|png
    green/*.jpg|png
    yellow/*.jpg|png   (optional, ignored by default)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from pathlib import Path

from PIL import Image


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


def unique_name(dst_dir: Path, stem: str, suffix: str) -> str:
    suffix = suffix.lower()
    name = f"{stem}{suffix}"
    idx = 1
    while (dst_dir / name).exists():
        name = f"{stem}_{idx}{suffix}"
        idx += 1
    return name


def ascii_safe_name(prefix: str, cls_name: str, src: Path) -> str:
    # Avoid non-ASCII path issues on some OpenCV builds in Windows.
    key = f"{src.as_posix()}::{src.stat().st_size}"
    h = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{cls_name}_{h}"


def is_image(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge light classification crops into det train split.")
    parser.add_argument("--light-root", type=str, default=r"G:/Dataset/车牌数据集/light")
    parser.add_argument("--det-root", type=str, default=r"G:/traffic_detect/prepared_comp_v6_highscore/det_mix")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-red", type=int, default=0, help="0 means use all red images")
    parser.add_argument("--max-green", type=int, default=0, help="0 means use all green images")
    parser.add_argument("--include-yellow", action="store_true", help="map yellow to green_light (class id 4)")
    parser.add_argument("--prefix", type=str, default="lightextra")
    parser.add_argument("--clean-prefix-first", action="store_true", help="remove existing files with the same prefix before merge")
    args = parser.parse_args()

    random.seed(args.seed)
    light_root = Path(args.light_root)
    det_root = Path(args.det_root)
    img_train = det_root / "images" / "train"
    lbl_train = det_root / "labels" / "train"
    ensure_dir(img_train)
    ensure_dir(lbl_train)

    if args.clean_prefix_first:
        old_imgs = list(img_train.glob(f"{args.prefix}_*"))
        old_lbls = list(lbl_train.glob(f"{args.prefix}_*"))
        for p in old_imgs:
            p.unlink(missing_ok=True)
        for p in old_lbls:
            p.unlink(missing_ok=True)

    class_map = {
        "red": 3,    # red_light
        "green": 4,  # green_light
    }
    if args.include_yellow:
        class_map["yellow"] = 4

    stats = {
        "light_root": str(light_root),
        "det_root": str(det_root),
        "clean_prefix_first": bool(args.clean_prefix_first),
        "added": {"red": 0, "green": 0, "yellow": 0},
        "skipped_invalid": 0,
    }

    for cls_name, cls_id in class_map.items():
        src_dir = light_root / cls_name
        if not src_dir.exists():
            continue
        files = [p for p in src_dir.iterdir() if p.is_file() and is_image(p)]
        random.shuffle(files)
        cap = args.max_red if cls_name == "red" else args.max_green if cls_name == "green" else 0
        if cap > 0:
            files = files[:cap]

        for src in files:
            try:
                with Image.open(src) as im:
                    w, h = im.size
                if w < 8 or h < 8:
                    stats["skipped_invalid"] += 1
                    continue
            except Exception:
                stats["skipped_invalid"] += 1
                continue

            # Full image as bbox: cx cy bw bh
            label_line = f"{cls_id} 0.500000 0.500000 1.000000 1.000000\n"
            safe_stem = ascii_safe_name(args.prefix, cls_name, src)
            out_name = unique_name(img_train, safe_stem, src.suffix)
            out_img = img_train / out_name
            out_lbl = lbl_train / f"{Path(out_name).stem}.txt"
            link_or_copy(src, out_img)
            out_lbl.write_text(label_line, encoding="utf-8")
            stats["added"][cls_name] += 1

    out_stats = det_root.parent / "light_merge_stats.json"
    out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
