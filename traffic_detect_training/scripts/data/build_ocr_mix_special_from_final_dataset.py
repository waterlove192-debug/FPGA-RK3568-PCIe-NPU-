#!/usr/bin/env python3
"""Build OCR manifests emphasizing special Chinese license plates.

Input packs expected under final_dataset:
  - CBLPRD_330_V1 (crop-level synthetic data)
  - CRPD (scene-level, txt polygon labels)
  - CLPD (scene-level, CSV polygon labels)
  - Existing OCR base mix (prepared/ocr_mix)

Outputs:
  - <out_root>/labels/train.txt
  - <out_root>/labels/val.txt
  - <out_root>/labels/charset.txt
  - <out_root>/stats.json
  - <out_root>/images/crpd_*/*.jpg (cropped plates)
  - <out_root>/images/clpd_*/*.jpg (cropped plates)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np


SPECIAL_CHARS = set("警挂领使学港澳临")
SPECIAL_TYPE_KEYWORDS = ("黄", "双层", "挂", "警", "使", "领", "港", "澳", "学", "黑")
VALID_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class OCRRow:
    image_abs: Path
    text: str
    source: str
    special: bool


def find_final_dataset(path_hint: str) -> Path:
    p = Path(path_hint)
    if p.exists() and (p / "CBLPRD_330_V1").exists() and (p / "CRPD").exists() and (p / "CLPD").exists():
        return p.resolve()

    root = Path("G:/Dataset")
    if root.exists():
        for c in root.rglob("final_dataset"):
            if (c / "CBLPRD_330_V1").exists() and (c / "CRPD").exists() and (c / "CLPD").exists():
                return c.resolve()
    raise FileNotFoundError(f"final_dataset not found from hint: {path_hint}")


def read_lines(path: Path, prefer_encoding: str = "utf-8") -> List[str]:
    # Try preferred encoding first, then common alternatives for Chinese datasets.
    for enc in (prefer_encoding, "utf-8-sig", "gb18030"):
        try:
            txt = path.read_text(encoding=enc)
            return [ln.strip() for ln in txt.splitlines() if ln.strip()]
        except UnicodeDecodeError:
            continue
    txt = path.read_text(encoding=prefer_encoding, errors="ignore")
    return [ln.strip() for ln in txt.splitlines() if ln.strip()]


def read_charset(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]


def sanitize_text(text: str) -> str:
    t = str(text).strip().upper().replace(" ", "")
    out: List[str] = []
    for ch in t:
        if ch in SPECIAL_CHARS:
            out.append(ch)
            continue
        o = ord(ch)
        # Keep digits, latin letters, and CJK chars.
        if 48 <= o <= 57 or 65 <= o <= 90 or 0x4E00 <= o <= 0x9FFF:
            out.append(ch)
    return "".join(out)


def is_special(text: str, plate_type: str = "") -> bool:
    if any(k in plate_type for k in SPECIAL_TYPE_KEYWORDS):
        return True
    return any(ch in SPECIAL_CHARS for ch in text)


def sample_rows(rows: Sequence[OCRRow], cap: int, seed: int) -> List[OCRRow]:
    if cap <= 0 or len(rows) <= cap:
        return list(rows)
    idx = list(range(len(rows)))
    rnd = random.Random(seed)
    rnd.shuffle(idx)
    return [rows[i] for i in idx[:cap]]


def parse_base_ocr_mix(base_root: Path) -> Tuple[List[OCRRow], List[OCRRow], List[str]]:
    labels = base_root / "labels"
    train_path = labels / "train.txt"
    val_path = labels / "val.txt"
    charset = read_charset(labels / "charset.txt")

    def load_manifest(path: Path, source_tag: str) -> List[OCRRow]:
        out: List[OCRRow] = []
        for ln in read_lines(path):
            parts = ln.split("\t")
            if len(parts) < 2:
                continue
            rel, txt = parts[0], sanitize_text(parts[1])
            src = parts[2].strip() if len(parts) >= 3 else source_tag
            if not txt:
                continue

            p = Path(rel)
            if not p.is_absolute():
                p = (base_root / rel).resolve()
            if not p.exists():
                continue
            out.append(OCRRow(image_abs=p, text=txt, source=src, special=is_special(txt)))
        return out

    return load_manifest(train_path, "ocr_mix"), load_manifest(val_path, "ocr_mix"), charset


def parse_cblprd_rows(cbl_root: Path, split: str) -> List[OCRRow]:
    path = cbl_root / f"{split}.txt"
    lines = read_lines(path, prefer_encoding="utf-8")
    out: List[OCRRow] = []
    for ln in lines:
        parts = ln.split(maxsplit=2)
        if len(parts) < 2:
            continue
        rel = parts[0]
        txt = sanitize_text(parts[1])
        ptype = parts[2] if len(parts) >= 3 else ""
        if not txt:
            continue
        img = (cbl_root / rel).resolve()
        if not img.exists():
            continue
        out.append(OCRRow(image_abs=img, text=txt, source=f"cblprd_{split}", special=is_special(txt, ptype)))
    return out


def find_image_for_label(label_path: Path, image_dir: Path) -> Path | None:
    stem = label_path.stem
    for ext in VALID_IMAGE_SUFFIXES:
        p = image_dir / f"{stem}{ext}"
        if p.exists():
            return p
    matches = list(image_dir.glob(f"{stem}.*"))
    return matches[0] if matches else None


def crop_by_quad(image, coords: Sequence[float], pad: int = 2):
    xs = coords[0::2]
    ys = coords[1::2]
    x1 = max(int(min(xs)) - pad, 0)
    y1 = max(int(min(ys)) - pad, 0)
    x2 = min(int(max(xs)) + pad, image.shape[1] - 1)
    y2 = min(int(max(ys)) + pad, image.shape[0] - 1)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def imread_unicode(path: Path):
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, image) -> bool:
    ext = path.suffix.lower() if path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def parse_crpd_rows(
    crpd_root: Path,
    split: str,
    out_crop_dir: Path,
    keep_special_all: bool,
    keep_common_cap: int,
    seed: int,
) -> List[OCRRow]:
    subsets = ["CRPD_single", "CRPD_double", "CRPD_multi"]
    special_rows: List[Tuple[Path, Sequence[float], str, str]] = []
    common_rows: List[Tuple[Path, Sequence[float], str, str]] = []

    for sub in subsets:
        label_dir = crpd_root / sub / split / "labels"
        image_dir = crpd_root / sub / split / "images"
        if not label_dir.exists():
            continue

        for lf in label_dir.glob("*.txt"):
            img_path = find_image_for_label(lf, image_dir)
            if img_path is None:
                continue
            for ln in read_lines(lf, prefer_encoding="utf-8"):
                toks = ln.split()
                if len(toks) < 10:
                    continue
                try:
                    coords = [float(x) for x in toks[:8]]
                    ptype = int(toks[8])
                except ValueError:
                    continue

                txt = sanitize_text(toks[9])
                if not txt:
                    continue

                # CRPD type: 0-blue, 1-yellow(single), 2-yellow(double), 3-white.
                sp = ptype in (1, 2) or is_special(txt)
                item = (img_path, coords, txt, f"crpd_{sub}_{split}")
                if sp:
                    special_rows.append(item)
                else:
                    common_rows.append(item)

    rnd = random.Random(seed + (17 if split == "train" else 29))
    if keep_special_all:
        chosen_special = special_rows
    else:
        idx = list(range(len(special_rows)))
        rnd.shuffle(idx)
        chosen_special = [special_rows[i] for i in idx[: max(0, keep_common_cap)]]

    if keep_common_cap > 0 and len(common_rows) > keep_common_cap:
        idx = list(range(len(common_rows)))
        rnd.shuffle(idx)
        chosen_common = [common_rows[i] for i in idx[:keep_common_cap]]
    else:
        chosen_common = common_rows

    out: List[OCRRow] = []
    out_crop_dir.mkdir(parents=True, exist_ok=True)
    crop_idx = 0
    for img_path, coords, txt, src in chosen_special:
        img = imread_unicode(img_path)
        if img is None:
            continue
        crop = crop_by_quad(img, coords, pad=2)
        if crop is None or crop.size == 0:
            continue
        if crop.shape[0] < 8 or crop.shape[1] < 16:
            continue

        crop_name = f"{split}_{crop_idx:08d}.jpg"
        crop_path = out_crop_dir / crop_name
        if not imwrite_unicode(crop_path, crop):
            continue
        out.append(OCRRow(image_abs=crop_path.resolve(), text=txt, source=src, special=True))
        crop_idx += 1

    for img_path, coords, txt, src in chosen_common:
        img = imread_unicode(img_path)
        if img is None:
            continue
        crop = crop_by_quad(img, coords, pad=2)
        if crop is None or crop.size == 0:
            continue
        if crop.shape[0] < 8 or crop.shape[1] < 16:
            continue

        crop_name = f"{split}_{crop_idx:08d}.jpg"
        crop_path = out_crop_dir / crop_name
        if not imwrite_unicode(crop_path, crop):
            continue
        out.append(OCRRow(image_abs=crop_path.resolve(), text=txt, source=src, special=is_special(txt)))
        crop_idx += 1
    return out


def parse_clpd_rows(
    clpd_csv: Path,
    clpd_image_root: Path,
    split_ratio: float,
    out_crop_train: Path,
    out_crop_val: Path,
    seed: int,
) -> Tuple[List[OCRRow], List[OCRRow]]:
    rows: List[Tuple[Path, List[float], str]] = []
    with clpd_csv.open("r", encoding="gb18030", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rel = r["path"].strip().replace("\\", "/")
                txt = sanitize_text(r["label"])
                coords = [
                    float(r["x1"]),
                    float(r["y1"]),
                    float(r["x2"]),
                    float(r["y2"]),
                    float(r["x3"]),
                    float(r["y3"]),
                    float(r["x4"]),
                    float(r["y4"]),
                ]
            except Exception:
                continue
            if not txt:
                continue

            p = (clpd_image_root / rel).resolve()
            if p.exists():
                rows.append((p, coords, txt))

    idx = list(range(len(rows)))
    rnd = random.Random(seed)
    rnd.shuffle(idx)
    cut = int(len(idx) * split_ratio)
    train_idx, val_idx = idx[:cut], idx[cut:]

    def build_out(indices: Iterable[int], out_dir: Path, split: str) -> List[OCRRow]:
        out_dir.mkdir(parents=True, exist_ok=True)
        out: List[OCRRow] = []
        c = 0
        for i in indices:
            img_path, coords, txt = rows[i]
            img = imread_unicode(img_path)
            if img is None:
                continue
            crop = crop_by_quad(img, coords, pad=2)
            if crop is None or crop.size == 0:
                continue
            if crop.shape[0] < 8 or crop.shape[1] < 16:
                continue
            crop_name = f"{split}_{c:06d}.jpg"
            crop_path = out_dir / crop_name
            if not imwrite_unicode(crop_path, crop):
                continue
            out.append(OCRRow(image_abs=crop_path.resolve(), text=txt, source="clpd", special=is_special(txt)))
            c += 1
        return out

    return build_out(train_idx, out_crop_train, "train"), build_out(val_idx, out_crop_val, "val")


def write_manifest(path: Path, rows: Sequence[OCRRow], special_repeat: int = 1) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            rep = special_repeat if r.special else 1
            rep = max(1, rep)
            for _ in range(rep):
                f.write(f"{r.image_abs.as_posix()}\t{r.text}\t{r.source}\n")
                n += 1
    return n


def write_charset(path: Path, base_charset: Sequence[str], rows: Sequence[OCRRow]) -> None:
    chars: List[str] = []
    seen = set()
    for ch in base_charset:
        if ch and ch not in seen:
            chars.append(ch)
            seen.add(ch)
    for r in rows:
        for ch in r.text:
            if ch not in seen:
                chars.append(ch)
                seen.add(ch)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chars) + "\n", encoding="utf-8")


def count_by_source(rows: Sequence[OCRRow]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        out[r.source] = out.get(r.source, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: kv[0]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build OCR mix with special plates from final_dataset.")
    ap.add_argument("--final-root", default="G:/Dataset/车牌数据集/final_dataset")
    ap.add_argument("--base-ocr-root", default="G:/traffic_detect/prepared/ocr_mix")
    ap.add_argument("--out-root", default="G:/traffic_detect/prepared/ocr_mix_special_v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cblprd-special-train-cap", type=int, default=80000)
    ap.add_argument("--cblprd-common-train-cap", type=int, default=20000)
    ap.add_argument("--cblprd-special-val-cap", type=int, default=8000)
    ap.add_argument("--cblprd-common-val-cap", type=int, default=2000)
    ap.add_argument("--crpd-train-common-cap", type=int, default=12000)
    ap.add_argument("--crpd-val-common-cap", type=int, default=1500)
    ap.add_argument("--special-repeat", type=int, default=2, help="Repeat factor for special samples in train manifest.")
    args = ap.parse_args()

    random.seed(args.seed)
    final_root = find_final_dataset(args.final_root)
    base_ocr_root = Path(args.base_ocr_root)
    out_root = Path(args.out_root)
    out_labels = out_root / "labels"
    out_images = out_root / "images"
    out_images.mkdir(parents=True, exist_ok=True)

    # 1) Existing OCR baseline.
    base_train, base_val, base_charset = parse_base_ocr_mix(base_ocr_root)

    # 2) CBLPRD (already cropped).
    cbl_root = final_root / "CBLPRD_330_V1"
    cbl_train = parse_cblprd_rows(cbl_root, "train")
    cbl_val = parse_cblprd_rows(cbl_root, "val")

    cbl_train_special = [r for r in cbl_train if r.special]
    cbl_train_common = [r for r in cbl_train if not r.special]
    cbl_val_special = [r for r in cbl_val if r.special]
    cbl_val_common = [r for r in cbl_val if not r.special]

    cbl_sel_train = sample_rows(cbl_train_special, args.cblprd_special_train_cap, args.seed + 101) + sample_rows(
        cbl_train_common, args.cblprd_common_train_cap, args.seed + 102
    )
    cbl_sel_val = sample_rows(cbl_val_special, args.cblprd_special_val_cap, args.seed + 103) + sample_rows(
        cbl_val_common, args.cblprd_common_val_cap, args.seed + 104
    )

    # 3) CRPD (crop from scene labels).
    crpd_root = final_root / "CRPD"
    crpd_train = parse_crpd_rows(
        crpd_root=crpd_root,
        split="train",
        out_crop_dir=out_images / "crpd_train",
        keep_special_all=True,
        keep_common_cap=args.crpd_train_common_cap,
        seed=args.seed,
    )
    crpd_val = parse_crpd_rows(
        crpd_root=crpd_root,
        split="val",
        out_crop_dir=out_images / "crpd_val",
        keep_special_all=True,
        keep_common_cap=args.crpd_val_common_cap,
        seed=args.seed,
    )

    # 4) CLPD (crop from CSV labels).
    clpd_csv = final_root / "CLPD" / "CLPD" / "CLPD.csv"
    clpd_image_root = final_root / "CLPD" / "CLPD"
    clpd_train, clpd_val = parse_clpd_rows(
        clpd_csv=clpd_csv,
        clpd_image_root=clpd_image_root,
        split_ratio=0.9,
        out_crop_train=out_images / "clpd_train",
        out_crop_val=out_images / "clpd_val",
        seed=args.seed + 301,
    )

    train_rows = [*base_train, *cbl_sel_train, *crpd_train, *clpd_train]
    val_rows = [*base_val, *cbl_sel_val, *crpd_val, *clpd_val]

    train_manifest = out_labels / "train.txt"
    val_manifest = out_labels / "val.txt"
    n_train_written = write_manifest(train_manifest, train_rows, special_repeat=args.special_repeat)
    n_val_written = write_manifest(val_manifest, val_rows, special_repeat=1)
    write_charset(out_labels / "charset.txt", base_charset, [*train_rows, *val_rows])

    stats = {
        "final_root": str(final_root),
        "base_ocr_root": str(base_ocr_root),
        "out_root": str(out_root),
        "raw_counts": {
            "base_train": len(base_train),
            "base_val": len(base_val),
            "cbl_selected_train": len(cbl_sel_train),
            "cbl_selected_val": len(cbl_sel_val),
            "crpd_train": len(crpd_train),
            "crpd_val": len(crpd_val),
            "clpd_train": len(clpd_train),
            "clpd_val": len(clpd_val),
            "train_total_before_repeat": len(train_rows),
            "val_total": len(val_rows),
            "train_total_written_after_repeat": n_train_written,
            "val_total_written": n_val_written,
        },
        "special_ratio": {
            "train_before_repeat": round(sum(1 for r in train_rows if r.special) / max(1, len(train_rows)), 6),
            "val": round(sum(1 for r in val_rows if r.special) / max(1, len(val_rows)), 6),
        },
        "source_counts_train": count_by_source(train_rows),
        "source_counts_val": count_by_source(val_rows),
        "special_repeat": int(args.special_repeat),
    }
    (out_root / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"train_manifest={train_manifest}")
    print(f"val_manifest={val_manifest}")
    print(f"charset={out_labels / 'charset.txt'}")


if __name__ == "__main__":
    main()
