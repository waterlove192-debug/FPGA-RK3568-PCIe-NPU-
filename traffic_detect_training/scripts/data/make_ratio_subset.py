#!/usr/bin/env python3
"""Create a ratio subset for YOLO detection dataset while keeping source balance."""

from __future__ import annotations

import argparse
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


def source_prefix(name: str) -> str:
    return name.split("_", 1)[0] if "_" in name else "unknown"


def grouped_sample(files: List[Path], keep_ratio: float, seed: int) -> List[Path]:
    rng = random.Random(seed)
    grouped: Dict[str, List[Path]] = {}
    for p in files:
        grouped.setdefault(source_prefix(p.name), []).append(p)

    selected: List[Path] = []
    for _, items in sorted(grouped.items(), key=lambda x: x[0]):
        rng.shuffle(items)
        keep_n = max(1, int(len(items) * keep_ratio)) if items else 0
        selected.extend(items[:keep_n])
    return sorted(selected)


def copy_split(src_root: Path, dst_root: Path, split: str, files: List[Path]) -> None:
    for img_path in files:
        stem = img_path.stem
        lbl_path = src_root / "labels" / split / f"{stem}.txt"
        dst_img = dst_root / "images" / split / img_path.name
        dst_lbl = dst_root / "labels" / split / lbl_path.name
        link_or_copy(img_path, dst_img)
        if lbl_path.exists():
            link_or_copy(lbl_path, dst_lbl)


def count_files(path: Path) -> int:
    if not path.exists():
        return 0
    return len([p for p in path.iterdir() if p.is_file()])


def write_yolov5_yaml(output_root: Path) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Create ratio subset from det_mix.")
    parser.add_argument("--src-root", required=True, help="Source root containing det_mix.")
    parser.add_argument("--out-root", required=True, help="Output root for new subset.")
    parser.add_argument("--keep-train", type=float, default=0.85, help="Keep ratio for train split.")
    parser.add_argument("--keep-val", type=float, default=0.85, help="Keep ratio for val split.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    src_root = Path(args.src_root).resolve()
    out_root = Path(args.out_root).resolve()
    src_det = src_root / "det_mix"
    out_det = out_root / "det_mix"

    for split in ("train", "val", "test"):
        ensure_dir(out_det / "images" / split)
        ensure_dir(out_det / "labels" / split)

    train_files = [p for p in (src_det / "images" / "train").iterdir() if p.is_file()]
    val_files = [p for p in (src_det / "images" / "val").iterdir() if p.is_file()]
    test_files = [p for p in (src_det / "images" / "test").iterdir() if p.is_file()]

    train_sel = grouped_sample(train_files, args.keep_train, args.seed)
    val_sel = grouped_sample(val_files, args.keep_val, args.seed + 1)
    test_sel = sorted(test_files)

    copy_split(src_det, out_det, "train", train_sel)
    copy_split(src_det, out_det, "val", val_sel)
    copy_split(src_det, out_det, "test", test_sel)

    write_yolov5_yaml(out_root)

    stats = {
        "source_root": str(src_root),
        "output_root": str(out_root),
        "keep_train": args.keep_train,
        "keep_val": args.keep_val,
        "seed": args.seed,
        "counts": {
            "train_images": count_files(out_det / "images" / "train"),
            "val_images": count_files(out_det / "images" / "val"),
            "test_images": count_files(out_det / "images" / "test"),
        },
    }
    (out_root / "subset_ratio_stats.json").write_text(__import__("json").dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"train={stats['counts']['train_images']} val={stats['counts']['val_images']} test={stats['counts']['test_images']}")
    print(f"yaml={out_root / 'traffic_5cls_yolov5.yaml'}")


if __name__ == "__main__":
    main()

