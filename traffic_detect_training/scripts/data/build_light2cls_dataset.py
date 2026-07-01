#!/usr/bin/env python3
"""Build a 2-class traffic-light detection dataset (red/green) from existing det_mix."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path


OLD_TO_NEW = {3: 0, 4: 1}  # red_light -> 0, green_light -> 1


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


def parse_label(path: Path):
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip().split()
        if len(s) != 5:
            continue
        try:
            cls = int(s[0])
            vals = [float(x) for x in s[1:]]
        except Exception:
            continue
        if cls in OLD_TO_NEW:
            out.append((OLD_TO_NEW[cls], *vals))
    return out


def main():
    ap = argparse.ArgumentParser(description="Build red/green 2-class dataset.")
    ap.add_argument("--src-det-root", default="G:/traffic_detect/prepared_comp_v7_ratio/det_mix")
    ap.add_argument("--dst-root", default="G:/traffic_detect/prepared_light2cls_v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=9000, help="0 means keep all")
    ap.add_argument("--max-val", type=int, default=0, help="0 means keep all")
    ap.add_argument("--max-test", type=int, default=0, help="0 means keep all")
    ap.add_argument("--clean-dst", action="store_true")
    ap.add_argument("--balanced-sample", action="store_true", help="for capped train split, keep red/green image presence balanced")
    args = ap.parse_args()

    random.seed(args.seed)
    src_root = Path(args.src_det_root)
    dst_root = Path(args.dst_root)

    if args.clean_dst and dst_root.exists():
        shutil.rmtree(dst_root)

    stats = {
        "src_det_root": str(src_root),
        "dst_root": str(dst_root),
        "splits": {},
        "class_presence": {"red_light": 0, "green_light": 0},
    }

    for split in ["train", "val", "test"]:
        src_img = src_root / "images" / split
        src_lbl = src_root / "labels" / split
        dst_img = dst_root / "images" / split
        dst_lbl = dst_root / "labels" / split
        ensure_dir(dst_img)
        ensure_dir(dst_lbl)

        items = []
        for img_path in src_img.glob("*"):
            if not img_path.is_file():
                continue
            lbl_path = src_lbl / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            labels = parse_label(lbl_path)
            if not labels:
                continue
            items.append((img_path, lbl_path, labels))

        cap = args.max_train if split == "train" else args.max_val if split == "val" else args.max_test
        if cap > 0 and len(items) > cap:
            if split == "train" and args.balanced_sample:
                both = []
                red_only = []
                green_only = []
                for it in items:
                    seen = {x[0] for x in it[2]}
                    has_r = 0 in seen
                    has_g = 1 in seen
                    if has_r and has_g:
                        both.append(it)
                    elif has_r:
                        red_only.append(it)
                    elif has_g:
                        green_only.append(it)

                random.shuffle(both)
                random.shuffle(red_only)
                random.shuffle(green_only)

                selected = []
                take_both = min(len(both), cap // 4)  # keep a portion of "both" samples
                selected.extend(both[:take_both])

                target_each = cap // 2
                cur_red = take_both
                cur_green = take_both
                need_red = max(0, target_each - cur_red)
                need_green = max(0, target_each - cur_green)

                selected.extend(red_only[:need_red])
                selected.extend(green_only[:need_green])

                # fill remaining slots from leftovers
                used_ids = {id(x) for x in selected}
                leftovers = [x for x in (both[take_both:] + red_only[need_red:] + green_only[need_green:]) if id(x) not in used_ids]
                random.shuffle(leftovers)
                if len(selected) < cap:
                    selected.extend(leftovers[: cap - len(selected)])
                items = selected[:cap]
            else:
                random.shuffle(items)
                items = items[:cap]

        for img_path, _lbl_path, labels in items:
            link_or_copy(img_path, dst_img / img_path.name)
            out_lbl = dst_lbl / f"{img_path.stem}.txt"
            with out_lbl.open("w", encoding="utf-8") as f:
                for cls, cx, cy, bw, bh in labels:
                    f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            seen = {x[0] for x in labels}
            if 0 in seen:
                stats["class_presence"]["red_light"] += 1
            if 1 in seen:
                stats["class_presence"]["green_light"] += 1

        stats["splits"][split] = len(items)

    # Write YOLOv5 data yaml
    y5_data = {
        "train": (dst_root / "images" / "train").as_posix(),
        "val": (dst_root / "images" / "val").as_posix(),
        "test": (dst_root / "images" / "test").as_posix(),
        "nc": 2,
        "names": ["red_light", "green_light"],
    }
    (dst_root / "traffic_light2cls.yaml").write_text(
        "train: {}\nval: {}\ntest: {}\nnc: 2\nnames: ['red_light', 'green_light']\n".format(
            y5_data["train"], y5_data["val"], y5_data["test"]
        ),
        encoding="utf-8",
    )

    (dst_root / "build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
