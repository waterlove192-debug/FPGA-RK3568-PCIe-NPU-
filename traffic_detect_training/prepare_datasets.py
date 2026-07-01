#!/usr/bin/env python3
"""Prepare a multi-source dataset for YOLOv6 detection and OCR training.

Sources supported in the provided workspace:
- BDD100K (10k images + 100k json labels)
- CCPD2020 (ccpd_green split)
- Indian vehicle license plate dataset (VOC xml)
- EU/US cars dataset (`娆х編杞︾墝`, VOC xml)
- European license plate crops (label from filename)
- Baza Slika (unlabeled, exported for pseudo-label stage)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import string
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parent


DETECT_CLASSES = ["vehicle", "person", "license_plate", "red_light", "green_light"]
CLASS_ID = {name: idx for idx, name in enumerate(DETECT_CLASSES)}

VEHICLE_CATS = {
    "car",
    "bus",
    "truck",
    "motor",
    "motorcycle",
    "bike",
    "rider",
    "other vehicle",
    "trailer",
    "train",
}
PERSON_CATS = {"person"}
VOC_VEHICLE_CATS = {"car", "bus", "train", "motorbike", "bicycle"}

PROVINCES = [
    "\u7696",
    "\u6caa",
    "\u6d25",
    "\u6e1d",
    "\u5180",
    "\u664b",
    "\u8499",
    "\u8fbd",
    "\u5409",
    "\u9ed1",
    "\u82cf",
    "\u6d59",
    "\u4eac",
    "\u95fd",
    "\u8d63",
    "\u9c81",
    "\u8c6b",
    "\u9102",
    "\u6e58",
    "\u7ca4",
    "\u6842",
    "\u743c",
    "\u5ddd",
    "\u8d35",
    "\u4e91",
    "\u85cf",
    "\u9655",
    "\u7518",
    "\u9752",
    "\u5b81",
    "\u65b0",
    "\u8b66",
    "\u5b66",
    "O",
]
ALPHABETS = list("ABCDEFGHJKLMNPQRSTUVWXYZO")
ADS = list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789O")


def discover_dataset_root(path: Path) -> Path:
    """Find the root that contains BDD100K and plate datasets."""
    if (path / "BDD100K").exists():
        return path

    for candidate in path.rglob("*"):
        if not candidate.is_dir():
            continue
        if (candidate / "BDD100K").exists():
            return candidate

    raise FileNotFoundError(
        f"Cannot locate dataset root under {path}. Expected a directory containing BDD100K."
    )


def find_plate_root(base_root: Path) -> Path:
    """Locate the sub-root that stores plate datasets (CN/EN/mis-encoded names)."""
    candidates = [
        base_root / "车牌识别",
        base_root / "杞︾墝璇嗗埆",
    ]
    for c in candidates:
        if c.exists():
            return c

    for d in base_root.iterdir():
        if not d.is_dir():
            continue
        name = d.name.lower()
        if ("车牌" in d.name) or ("识别" in d.name) or ("license" in name and "plate" in name):
            return d
    return base_root


def first_existing_dir(paths: Sequence[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists() and p.is_dir():
            return p
    return None


def choose_split_by_hash(key: str) -> str:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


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


def sanitize_text(text: str) -> str:
    text = text.strip().upper()
    text = re.sub(r"[_\-\s]+", "", text)
    # Keep alnum + CJK chars only.
    out = []
    for ch in text:
        if ch.isalnum():
            out.append(ch)
            continue
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF:
            out.append(ch)
    return "".join(out)


def safe_open_image(path: Path) -> Image.Image:
    return Image.open(str(path)).convert("RGB")


def clip_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Optional[Tuple[float, float, float, float]]:
    x1 = max(0.0, min(float(w - 1), float(x1)))
    y1 = max(0.0, min(float(h - 1), float(y1)))
    x2 = max(0.0, min(float(w - 1), float(x2)))
    y2 = max(0.0, min(float(h - 1), float(y2)))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return None
    return x1, y1, x2, y2


def box_to_yolo(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Tuple[float, float, float, float]:
    cx = ((x1 + x2) * 0.5) / float(w)
    cy = ((y1 + y2) * 0.5) / float(h)
    bw = (x2 - x1) / float(w)
    bh = (y2 - y1) / float(h)
    return cx, cy, bw, bh


def unique_name(dst_dir: Path, prefix: str, stem: str, suffix: str) -> str:
    suffix = suffix.lower() if suffix else ".jpg"
    name = f"{prefix}_{stem}{suffix}"
    idx = 1
    while (dst_dir / name).exists():
        name = f"{prefix}_{stem}_{idx}{suffix}"
        idx += 1
    return name


@dataclass
class DetStats:
    total: int = 0
    per_source: Dict[str, int] = field(default_factory=dict)
    per_split: Dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 0, "test": 0})

    def add(self, source: str, split: str) -> None:
        self.total += 1
        self.per_source[source] = self.per_source.get(source, 0) + 1
        self.per_split[split] = self.per_split.get(split, 0) + 1


@dataclass
class OCRStats:
    total: int = 0
    per_source: Dict[str, int] = field(default_factory=dict)
    per_split: Dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 0, "test": 0})
    charset: set = field(default_factory=set)

    def add(self, source: str, split: str, text: str) -> None:
        self.total += 1
        self.per_source[source] = self.per_source.get(source, 0) + 1
        self.per_split[split] = self.per_split.get(split, 0) + 1
        for ch in text:
            self.charset.add(ch)


class DatasetBuilder:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.det_root = output_root / "det_mix"
        self.ocr_root = output_root / "ocr_mix"
        self.unlabeled_root = output_root / "unlabeled"
        self.det_stats = DetStats()
        self.ocr_stats = OCRStats()
        self.ocr_lines = {"train": [], "val": [], "test": []}
        self.unlabeled_lists = {}

        for split in ("train", "val", "test"):
            ensure_dir(self.det_root / "images" / split)
            ensure_dir(self.det_root / "labels" / split)
            ensure_dir(self.ocr_root / "images" / split)
        ensure_dir(self.unlabeled_root)

    def add_det(
        self,
        source: str,
        split: str,
        image_path: Path,
        labels: Sequence[Tuple[int, float, float, float, float]],
        include_empty: bool = False,
    ) -> Optional[Path]:
        if (not labels) and (not include_empty):
            return None
        img_dst_dir = self.det_root / "images" / split
        lbl_dst_dir = self.det_root / "labels" / split
        name = unique_name(img_dst_dir, source, image_path.stem, image_path.suffix)
        img_dst = img_dst_dir / name
        lbl_dst = lbl_dst_dir / f"{Path(name).stem}.txt"
        link_or_copy(image_path, img_dst)
        with open(lbl_dst, "w", encoding="utf-8") as f:
            for cls_id, cx, cy, bw, bh in labels:
                f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        self.det_stats.add(source, split)
        return img_dst

    def add_ocr(
        self,
        source: str,
        split: str,
        image_path: Path,
        text: str,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        pad: int = 2,
    ) -> Optional[Path]:
        text = sanitize_text(text)
        if len(text) < 4:
            return None
        out_dir = self.ocr_root / "images" / split
        ext = ".jpg"
        name = unique_name(out_dir, source, image_path.stem, ext)
        out_path = out_dir / name

        with safe_open_image(image_path) as im:
            w, h = im.size
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                x1, y1, x2, y2 = (
                    max(0, int(x1) - pad),
                    max(0, int(y1) - pad),
                    min(w - 1, int(x2) + pad),
                    min(h - 1, int(y2) + pad),
                )
                if x2 <= x1 + 1 or y2 <= y1 + 1:
                    return None
                im = im.crop((x1, y1, x2, y2))
            im.save(out_path, quality=95)

        rel = out_path.relative_to(self.ocr_root).as_posix()
        self.ocr_lines[split].append(f"{rel}\t{text}\t{source}")
        self.ocr_stats.add(source, split, text)
        return out_path

    def add_unlabeled(self, source: str, image_path: Path) -> None:
        out_dir = self.unlabeled_root / source
        ensure_dir(out_dir)
        name = unique_name(out_dir, source, image_path.stem, image_path.suffix)
        out = out_dir / name
        link_or_copy(image_path, out)
        self.unlabeled_lists.setdefault(source, []).append(out.relative_to(self.output_root).as_posix())

    def finalize(self, yolov6_data_yaml_path: Path) -> None:
        # OCR manifests + charset
        lbl_dir = self.ocr_root / "labels"
        ensure_dir(lbl_dir)
        for split, lines in self.ocr_lines.items():
            with open(lbl_dir / f"{split}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
                if lines:
                    f.write("\n")
        charset = sorted(self.ocr_stats.charset)
        with open(lbl_dir / "charset.txt", "w", encoding="utf-8") as f:
            for ch in charset:
                f.write(ch + "\n")

        # Unlabeled manifests
        for source, lines in self.unlabeled_lists.items():
            with open(self.unlabeled_root / f"{source}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
                if lines:
                    f.write("\n")

        # YOLOv6 dataset yaml
        ensure_dir(yolov6_data_yaml_path.parent)
        train_path = (self.det_root / "images" / "train").resolve().as_posix()
        val_path = (self.det_root / "images" / "val").resolve().as_posix()
        test_path = (self.det_root / "images" / "test").resolve().as_posix()
        yaml_text = (
            f"train: {train_path}\n"
            f"val: {val_path}\n"
            f"test: {test_path}\n"
            "is_coco: False\n"
            f"nc: {len(DETECT_CLASSES)}\n"
            "names: ["
            + ", ".join(f"'{x}'" for x in DETECT_CLASSES)
            + "]\n"
        )
        with open(yolov6_data_yaml_path, "w", encoding="utf-8") as f:
            f.write(yaml_text)

        # stats
        stats = {
            "det": {
                "total": self.det_stats.total,
                "per_source": self.det_stats.per_source,
                "per_split": self.det_stats.per_split,
            },
            "ocr": {
                "total": self.ocr_stats.total,
                "per_source": self.ocr_stats.per_source,
                "per_split": self.ocr_stats.per_split,
                "charset_size": len(self.ocr_stats.charset),
            },
            "unlabeled": {k: len(v) for k, v in self.unlabeled_lists.items()},
        }
        with open(self.output_root / "prepare_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)


def parse_ccpd_bbox_and_text(image_path: Path) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[str]]:
    stem = image_path.stem
    parts = stem.split("-")
    if len(parts) < 5:
        return None, None

    # bbox: x1&y1_x2&y2
    bbox_token = parts[2]
    if "_" not in bbox_token:
        return None, None
    try:
        p1, p2 = bbox_token.split("_")
        x1, y1 = [int(x) for x in p1.split("&")]
        x2, y2 = [int(x) for x in p2.split("&")]
    except Exception:
        return None, None

    # text: index sequence in parts[4]
    text = None
    idx_token = parts[4]
    try:
        idx = [int(x) for x in idx_token.split("_")]
        if len(idx) >= 2:
            chars = [PROVINCES[idx[0]], ALPHABETS[idx[1]]]
            for x in idx[2:]:
                chars.append(ADS[x])
            text = "".join(chars)
    except Exception:
        text = None

    return (x1, y1, x2, y2), text


def process_ccpd(builder: DatasetBuilder, base_root: Path) -> None:
    plate_root = find_plate_root(base_root)
    ccpd_dir = plate_root / "CCPD2020" / "ccpd_green"
    if not ccpd_dir.exists():
        print(f"[WARN] CCPD not found: {ccpd_dir}")
        return
    for split in ("train", "val", "test"):
        split_dir = ccpd_dir / split
        if not split_dir.exists():
            continue
        for image_path in split_dir.glob("*.*"):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            try:
                with safe_open_image(image_path) as im:
                    w, h = im.size
            except Exception:
                continue
            bbox, text = parse_ccpd_bbox_and_text(image_path)
            if not bbox:
                continue
            clipped = clip_box(*bbox, w, h)
            if not clipped:
                continue
            x1, y1, x2, y2 = clipped
            cx, cy, bw, bh = box_to_yolo(x1, y1, x2, y2, w, h)
            builder.add_det("ccpd", split, image_path, [(CLASS_ID["license_plate"], cx, cy, bw, bh)], include_empty=False)
            if text:
                builder.add_ocr("ccpd", split, image_path, text, bbox=clipped)


def parse_bdd_labels(json_path: Path, w: int, h: int) -> List[Tuple[int, float, float, float, float]]:
    labels: List[Tuple[int, float, float, float, float]] = []
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return labels
    frames = data.get("frames") or []
    if not frames:
        return labels
    objs = frames[0].get("objects") or []
    for obj in objs:
        cat = str(obj.get("category", "")).lower()
        box = obj.get("box2d")
        if not box:
            continue
        cls_name = None
        if cat in VEHICLE_CATS:
            cls_name = "vehicle"
        elif cat in PERSON_CATS:
            cls_name = "person"
        elif cat == "traffic light":
            color = str((obj.get("attributes") or {}).get("trafficLightColor", "")).lower()
            if color == "red":
                cls_name = "red_light"
            elif color == "green":
                cls_name = "green_light"
        if cls_name is None:
            continue
        clipped = clip_box(box.get("x1", 0), box.get("y1", 0), box.get("x2", 0), box.get("y2", 0), w, h)
        if not clipped:
            continue
        cx, cy, bw, bh = box_to_yolo(*clipped, w, h)
        labels.append((CLASS_ID[cls_name], cx, cy, bw, bh))
    return labels


def process_bdd(builder: DatasetBuilder, base_root: Path) -> None:
    bdd_root = base_root / "BDD100K"
    img_root = bdd_root / "10k"
    json_root = bdd_root / "100k"
    if not img_root.exists() or not json_root.exists():
        print(f"[WARN] BDD directories not found under {bdd_root}")
        return

    # Build a global json index first. Some releases do not keep 10k image split
    # names aligned with 100k json split names (especially val), so we should
    # match by stem globally and then assign train/val/test by stable hash.
    json_index: Dict[str, Path] = {}
    for split in ("train", "val", "test"):
        split_json = json_root / split
        if not split_json.exists():
            continue
        for js in split_json.glob("*.json"):
            if js.stem not in json_index:
                json_index[js.stem] = js

    if not json_index:
        print(f"[WARN] No BDD json files found under {json_root}")
        return

    matched = 0
    kept = 0
    for split in ("train", "val", "test"):
        split_img = img_root / split
        if not split_img.exists():
            continue
        for img_path in split_img.glob("*.jpg"):
            js = json_index.get(img_path.stem)
            if js is None:
                continue
            matched += 1
            try:
                with safe_open_image(img_path) as im:
                    w, h = im.size
            except Exception:
                continue
            labels = parse_bdd_labels(js, w, h)
            if not labels:
                continue
            det_split = choose_split_by_hash(f"bdd100k::{img_path.stem}")
            builder.add_det("bdd100k", det_split, img_path, labels, include_empty=False)
            kept += 1

    print(f"[INFO] BDD matched={matched} kept_with_labels={kept}")


def process_voc2007(builder: DatasetBuilder, base_root: Path) -> None:
    voc_root = first_existing_dir(
        [
            base_root / "VOC2007",
            base_root.parent / "VOC2007",
        ]
    )
    if voc_root is None:
        print(f"[WARN] VOC2007 not found under {base_root} or {base_root.parent}")
        return

    ann_dir = voc_root / "Annotations"
    img_dir = voc_root / "JPEGImages"
    if not ann_dir.exists() or not img_dir.exists():
        print(f"[WARN] VOC2007 structure incomplete: {voc_root}")
        return

    ids_trainval: List[str] = []
    ids_test: List[str] = []
    trainval_txt = voc_root / "ImageSets" / "Main" / "trainval.txt"
    test_txt = voc_root / "ImageSets" / "Main" / "test.txt"

    if trainval_txt.exists():
        ids_trainval = [x.strip() for x in trainval_txt.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
    if test_txt.exists():
        ids_test = [x.strip() for x in test_txt.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
    if not ids_trainval and not ids_test:
        ids_trainval = [p.stem for p in ann_dir.glob("*.xml")]

    def _process_one(sample_id: str, split: str) -> bool:
        xml_path = ann_dir / f"{sample_id}.xml"
        if not xml_path.exists():
            return False
        img_size, objs, filename_hint = parse_voc_xml(xml_path)
        if not objs:
            return False
        img_path = locate_image_by_filename(img_dir, filename_hint, sample_id)
        if img_path is None:
            return False
        try:
            with safe_open_image(img_path) as im:
                w, h = im.size
        except Exception:
            if img_size is None:
                return False
            w, h = img_size

        labels = []
        for name, bbox in objs:
            cat = str(name).strip().lower()
            if cat in VOC_VEHICLE_CATS:
                cls_name = "vehicle"
            elif cat in PERSON_CATS:
                cls_name = "person"
            else:
                continue
            clipped = clip_box(*bbox, w, h)
            if not clipped:
                continue
            cx, cy, bw, bh = box_to_yolo(*clipped, w, h)
            labels.append((CLASS_ID[cls_name], cx, cy, bw, bh))

        if not labels:
            return False
        builder.add_det("voc2007", split, img_path, labels, include_empty=False)
        return True

    kept = 0
    for sample_id in ids_trainval:
        split = choose_split_by_hash(f"voc2007::{sample_id}")
        if _process_one(sample_id, split):
            kept += 1
    for sample_id in ids_test:
        if _process_one(sample_id, "test"):
            kept += 1

    print(f"[INFO] VOC2007 kept_with_labels={kept}")


def parse_voc_xml(xml_path: Path) -> Tuple[Optional[Tuple[int, int]], List[Tuple[str, Tuple[float, float, float, float]]], Optional[str]]:
    """Return (img_size, objects[(name,bbox)], filename_field)."""
    try:
        root = ET.parse(str(xml_path)).getroot()
    except Exception:
        return None, [], None

    filename_text = root.findtext("filename")
    size_node = root.find("size")
    if size_node is None:
        img_size = None
    else:
        try:
            w = int(float(size_node.findtext("width", "0")))
            h = int(float(size_node.findtext("height", "0")))
            img_size = (w, h) if w > 0 and h > 0 else None
        except Exception:
            img_size = None

    objs = []
    for obj in root.findall("object"):
        name = obj.findtext("name", default="").strip()
        box_node = obj.find("bndbox")
        if box_node is None:
            continue
        try:
            x1 = float(box_node.findtext("xmin", "0"))
            y1 = float(box_node.findtext("ymin", "0"))
            x2 = float(box_node.findtext("xmax", "0"))
            y2 = float(box_node.findtext("ymax", "0"))
        except Exception:
            continue
        objs.append((name, (x1, y1, x2, y2)))

    return img_size, objs, filename_text


def locate_image_by_filename(base_dir: Path, filename_hint: Optional[str], xml_stem: str) -> Optional[Path]:
    candidates = []
    if filename_hint:
        hint = Path(filename_hint).name
        if hint:
            candidates.append(base_dir / hint)
            # Some files append an extra extension, keep both variants.
            if "." in hint:
                candidates.append(base_dir / Path(hint).stem)
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        candidates.append(base_dir / f"{xml_stem}{ext}")
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    # fallback recursive search by stem
    for found in base_dir.rglob(f"{xml_stem}.*"):
        if found.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            return found
    return None


def process_indian(builder: DatasetBuilder, base_root: Path) -> None:
    plate_root = find_plate_root(base_root)
    ind_root = plate_root / "Indian_vehicle_license_plate_dataset"
    if not ind_root.exists():
        print(f"[WARN] Indian dataset not found: {ind_root}")
        return
    xml_files = list(ind_root.rglob("*.xml"))
    if not xml_files:
        return
    for xml_path in xml_files:
        img_size, objs, filename_hint = parse_voc_xml(xml_path)
        if not objs:
            continue
        img_path = locate_image_by_filename(xml_path.parent, filename_hint, xml_path.stem)
        if img_path is None:
            # try root-level search once
            img_path = locate_image_by_filename(ind_root, filename_hint, xml_path.stem)
        if img_path is None:
            continue
        split = choose_split_by_hash(f"indian::{img_path.name}")
        try:
            with safe_open_image(img_path) as im:
                w, h = im.size
        except Exception:
            if img_size is None:
                continue
            w, h = img_size

        det_labels = []
        for text, bbox in objs:
            clipped = clip_box(*bbox, w, h)
            if not clipped:
                continue
            cx, cy, bw, bh = box_to_yolo(*clipped, w, h)
            det_labels.append((CLASS_ID["license_plate"], cx, cy, bw, bh))
            builder.add_ocr("indian", split, img_path, text, bbox=clipped)
        if det_labels:
            builder.add_det("indian", split, img_path, det_labels, include_empty=False)


def process_euro_usa_voc(builder: DatasetBuilder, base_root: Path) -> None:
    plate_root = find_plate_root(base_root)
    ds_root = first_existing_dir(
        [
            plate_root / "欧美车牌",
            plate_root / "娆х編杞︾墝",
        ]
    )
    if ds_root is None:
        for d in plate_root.iterdir():
            if not d.is_dir():
                continue
            name = d.name.lower()
            if ("欧美" in d.name) or ("euro" in name) or ("usa" in name):
                ds_root = d
                break
    if ds_root is None:
        print(f"[WARN] EU/US VOC dataset not found under: {plate_root}")
        return
    ann_dir = ds_root / "annotations"
    img_dir = ds_root / "images"
    if not ann_dir.exists() or not img_dir.exists():
        print(f"[WARN] EU/US VOC dataset not found: {ds_root}")
        return
    for xml_path in ann_dir.glob("*.xml"):
        img_size, objs, filename_hint = parse_voc_xml(xml_path)
        if not objs:
            continue
        img_path = locate_image_by_filename(img_dir, filename_hint, xml_path.stem)
        if img_path is None:
            continue
        split = choose_split_by_hash(f"euro_usa::{img_path.name}")
        try:
            with safe_open_image(img_path) as im:
                w, h = im.size
        except Exception:
            if img_size is None:
                continue
            w, h = img_size
        det_labels = []
        for _, bbox in objs:
            clipped = clip_box(*bbox, w, h)
            if not clipped:
                continue
            cx, cy, bw, bh = box_to_yolo(*clipped, w, h)
            det_labels.append((CLASS_ID["license_plate"], cx, cy, bw, bh))
        if det_labels:
            builder.add_det("euro_usa_voc", split, img_path, det_labels, include_empty=False)


def process_european_crops(builder: DatasetBuilder, base_root: Path) -> None:
    plate_root = find_plate_root(base_root)
    eu_root = plate_root / "European_License_Plates_Dataset" / "dataset_final"
    if not eu_root.exists():
        print(f"[WARN] European crop dataset not found: {eu_root}")
        return
    for img_path in eu_root.rglob("*.*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        parent_name = img_path.parent.name.lower()
        if parent_name in {"train", "val", "test"}:
            split = parent_name
        else:
            split = choose_split_by_hash(f"europe::{img_path.name}")
        try:
            with safe_open_image(img_path) as im:
                w, h = im.size
        except Exception:
            continue

        # Full image is the plate region for detection.
        cx, cy, bw, bh = box_to_yolo(0, 0, w - 1, h - 1, w, h)
        builder.add_det("europe_crop", split, img_path, [(CLASS_ID["license_plate"], cx, cy, bw, bh)], include_empty=False)

        # OCR label from file stem.
        stem = re.sub(r"_\d+$", "", img_path.stem)
        text = sanitize_text(stem)
        if text:
            builder.add_ocr("europe_crop", split, img_path, text, bbox=None)


def process_baza_unlabeled(builder: DatasetBuilder, base_root: Path) -> None:
    plate_root = find_plate_root(base_root)
    baza_root = plate_root / "baza_slika"
    if not baza_root.exists():
        print(f"[WARN] Baza Slika not found: {baza_root}")
        return
    for img_path in baza_root.rglob("*.*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        builder.add_unlabeled("baza_slika", img_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare mixed detection + OCR dataset.")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="G:/Dataset",
        help="Root directory that contains BDD100K and plate datasets.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "prepared"),
        help="Output root for prepared datasets.",
    )
    parser.add_argument(
        "--yolov6-data-yaml",
        type=str,
        default=str(ROOT / "YOLOv6-main" / "data" / "traffic_mix.yaml"),
        help="Path to write YOLOv6 data yaml.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic operations.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    dataset_root = discover_dataset_root(Path(args.dataset_root))
    output_root = Path(args.output_root)
    ensure_dir(output_root)
    builder = DatasetBuilder(output_root)

    print(f"[INFO] dataset_root={dataset_root}")
    print(f"[INFO] output_root={output_root}")

    process_bdd(builder, dataset_root)
    process_voc2007(builder, dataset_root)
    process_ccpd(builder, dataset_root)
    process_indian(builder, dataset_root)
    process_euro_usa_voc(builder, dataset_root)
    process_european_crops(builder, dataset_root)
    process_baza_unlabeled(builder, dataset_root)

    builder.finalize(Path(args.yolov6_data_yaml))
    print("[INFO] done.")
    print(f"[INFO] detection samples: {builder.det_stats.total}")
    print(f"[INFO] ocr samples: {builder.ocr_stats.total}")
    print(f"[INFO] unlabeled baza samples: {len(builder.unlabeled_lists.get('baza_slika', []))}")


if __name__ == "__main__":
    main()

