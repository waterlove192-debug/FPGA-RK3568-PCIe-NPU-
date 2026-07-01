#!/usr/bin/env python3
"""Merge external special-plate OCR manifests into current OCR training manifests."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple


SPECIAL_CHARS = set("警挂领使学")


def read_manifest(path: Path) -> List[Tuple[str, str, str]]:
    rows: List[Tuple[str, str, str]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        rel = parts[0].strip()
        txt = parts[1].strip()
        src = parts[2].strip() if len(parts) >= 3 else "unknown"
        if not rel or not txt:
            continue
        rows.append((rel, txt, src))
    return rows


def as_abs_row(root: Path, rel: str, txt: str, src: str) -> str:
    p = Path(rel)
    if not p.is_absolute():
        p = (root / rel).resolve()
    return f"{p.as_posix()}\t{txt}\t{src}"


def keep_special(text: str) -> bool:
    return any(ch in SPECIAL_CHARS for ch in text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge special OCR manifests.")
    parser.add_argument("--base-root", required=True, help="Base OCR root (contains labels/train.txt, labels/val.txt).")
    parser.add_argument("--special-root", required=True, help="External special OCR root.")
    parser.add_argument("--out-train", default="", help="Output merged train manifest path.")
    parser.add_argument("--out-val", default="", help="Output merged val manifest path.")
    parser.add_argument("--train-repeat", type=int, default=4, help="Repeat factor for special train samples.")
    parser.add_argument("--special-source", default="special_cn", help="Source tag for merged special samples.")
    parser.add_argument("--only-special", action="store_true", help="Only keep rows with 警/挂/领/使/学.")
    args = parser.parse_args()

    base_root = Path(args.base_root)
    special_root = Path(args.special_root)
    base_labels = base_root / "labels"
    special_labels = special_root / "labels"

    base_train_path = base_labels / "train.txt"
    base_val_path = base_labels / "val.txt"
    special_train_path = special_labels / "train.txt"
    special_val_path = special_labels / "val.txt"

    out_train = Path(args.out_train) if args.out_train else (base_labels / "train_with_special.txt")
    out_val = Path(args.out_val) if args.out_val else (base_labels / "val_with_special.txt")
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)

    base_train_rows = read_manifest(base_train_path)
    base_val_rows = read_manifest(base_val_path)
    special_train_rows = read_manifest(special_train_path)
    special_val_rows = read_manifest(special_val_path)

    if args.only_special:
        special_train_rows = [r for r in special_train_rows if keep_special(r[1])]
        special_val_rows = [r for r in special_val_rows if keep_special(r[1])]

    merged_train: List[str] = [f"{rel}\t{txt}\t{src}" for rel, txt, src in base_train_rows]
    merged_val: List[str] = [f"{rel}\t{txt}\t{src}" for rel, txt, src in base_val_rows]

    special_train_lines = [as_abs_row(special_root, rel, txt, args.special_source) for rel, txt, _ in special_train_rows]
    special_val_lines = [as_abs_row(special_root, rel, txt, args.special_source) for rel, txt, _ in special_val_rows]

    repeat = max(1, int(args.train_repeat))
    for _ in range(repeat):
        merged_train.extend(special_train_lines)
    merged_val.extend(special_val_lines)

    out_train.write_text("\n".join(merged_train) + "\n", encoding="utf-8")
    out_val.write_text("\n".join(merged_val) + "\n", encoding="utf-8")

    print(f"base_train={len(base_train_rows)} base_val={len(base_val_rows)}")
    print(f"special_train={len(special_train_rows)} special_val={len(special_val_rows)}")
    print(f"merged_train={len(merged_train)} merged_val={len(merged_val)}")
    print(f"out_train={out_train}")
    print(f"out_val={out_val}")


if __name__ == "__main__":
    main()

