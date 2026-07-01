#!/usr/bin/env python3
"""Train a lightweight OCR model (CTC) for license plate recognition."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_charset(path: Path) -> List[str]:
    chars = []
    for line in path.read_text(encoding="utf-8").splitlines():
        ch = line.rstrip("\n")
        if ch:
            chars.append(ch)
    return chars


def read_manifest(path: Path) -> List[Tuple[str, str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        rel = parts[0]
        txt = parts[1]
        src = parts[2] if len(parts) >= 3 else "unknown"
        rows.append((rel, txt, src))
    return rows


@dataclass
class Sample:
    image_path: Path
    text: str
    source: str


class OCRDataset(Dataset):
    def __init__(
        self,
        root: Path,
        manifest_path: Path,
        char_to_idx: dict,
        img_h: int,
        img_w: int,
        train: bool = False,
    ) -> None:
        self.root = root
        self.char_to_idx = char_to_idx
        self.samples: List[Sample] = []
        for rel, text, src in read_manifest(manifest_path):
            if not text:
                continue
            # Skip samples with unknown chars.
            if any(ch not in self.char_to_idx for ch in text):
                continue
            p = root / rel
            if not p.exists():
                continue
            self.samples.append(Sample(p, text, src))

        aug = [
            transforms.Resize((img_h, img_w)),
        ]
        if train:
            aug.extend(
                [
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                ]
            )
        aug.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        self.tf = transforms.Compose(aug)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(str(s.image_path)).convert("RGB")
        img_t = self.tf(img)
        target = [self.char_to_idx[ch] for ch in s.text]
        return img_t, torch.tensor(target, dtype=torch.long), len(target), s.text


def ctc_collate(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = torch.cat([b[1] for b in batch], dim=0)
    target_lengths = torch.tensor([b[2] for b in batch], dtype=torch.long)
    raw_texts = [b[3] for b in batch]
    return images, targets, target_lengths, raw_texts


class ConvBNAct(nn.Module):
    def __init__(self, c1: int, c2: int, k: int, s: int, p: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c1, c2, k, s, p, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class LPROCRNet(nn.Module):
    """A lightweight CTC OCR model (LPRNet-style practical replacement)."""

    def __init__(self, num_classes: int, rnn_hidden: int = 256) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBNAct(3, 64, 3, 1, 1),
            nn.MaxPool2d((2, 2), (2, 2)),  # H/2 W/2
            ConvBNAct(64, 128, 3, 1, 1),
            nn.MaxPool2d((2, 2), (2, 2)),  # H/4 W/4
            ConvBNAct(128, 256, 3, 1, 1),
            ConvBNAct(256, 256, 3, 1, 1),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/8 W/4
            ConvBNAct(256, 512, 3, 1, 1),
            ConvBNAct(512, 512, 3, 1, 1),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/16 W/4
            ConvBNAct(512, 512, 1, 1, 0),
        )
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=rnn_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
            dropout=0.1,
        )
        self.classifier = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        x = self.features(x)  # [B, C, 1, T]
        x = x.squeeze(2)  # [B, C, T]
        x = x.permute(2, 0, 1).contiguous()  # [T, B, C]
        x, _ = self.rnn(x)  # [T, B, 2H]
        x = self.classifier(x)  # [T, B, num_classes]
        return x


def ctc_decode(logits: torch.Tensor, idx_to_char: Sequence[str], blank: int = 0) -> List[str]:
    # logits: [T, B, C]
    pred = logits.argmax(dim=2).transpose(0, 1)  # [B, T]
    out = []
    for row in pred:
        seq = []
        prev = blank
        for p in row.tolist():
            if p != blank and p != prev:
                seq.append(idx_to_char[p])
            prev = p
        out.append("".join(seq))
    return out


def evaluate(model, loader, criterion, device, idx_to_char, blank_idx):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for images, targets, target_lengths, raw_texts in tqdm(loader, desc="val", leave=False):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            logits = model(images)
            log_probs = logits.log_softmax(2)
            input_lengths = torch.full(
                size=(images.size(0),),
                fill_value=log_probs.size(0),
                dtype=torch.long,
                device=device,
            )
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            total_loss += loss.item() * images.size(0)
            total += images.size(0)
            pred_texts = ctc_decode(logits, idx_to_char, blank=blank_idx)
            for p, g in zip(pred_texts, raw_texts):
                if p == g:
                    correct += 1
    return total_loss / max(1, total), correct / max(1, total)


def train(args):
    set_seed(args.seed)
    data_root = Path(args.data_root)
    label_root = data_root / "labels"
    charset = read_charset(label_root / "charset.txt")
    # CTC blank at index 0.
    idx_to_char = ["<blank>"] + charset
    char_to_idx = {ch: i + 1 for i, ch in enumerate(charset)}
    blank_idx = 0

    train_manifest = Path(args.train_manifest) if args.train_manifest else (label_root / "train.txt")
    val_manifest = Path(args.val_manifest) if args.val_manifest else (label_root / "val.txt")

    train_ds = OCRDataset(
        root=data_root,
        manifest_path=train_manifest,
        char_to_idx=char_to_idx,
        img_h=args.img_h,
        img_w=args.img_w,
        train=True,
    )
    val_ds = OCRDataset(
        root=data_root,
        manifest_path=val_manifest,
        char_to_idx=char_to_idx,
        img_h=args.img_h,
        img_w=args.img_w,
        train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=ctc_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=ctc_collate,
    )

    device = torch.device(args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = LPROCRNet(num_classes=len(idx_to_char), rnn_hidden=args.rnn_hidden).to(device)
    criterion = nn.CTCLoss(blank=blank_idx, reduction="mean", zero_infinity=True)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "charset": charset,
        "num_classes": len(idx_to_char),
        "img_h": args.img_h,
        "img_w": args.img_w,
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    best_acc = -1.0
    start_epoch = 1
    did_partial_load = False
    if args.weights:
        ckpt = torch.load(args.weights, map_location=device)
        ckpt_model = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        try:
            model.load_state_dict(ckpt_model, strict=True)
            print(f"[INFO] loaded weights strictly from {args.weights}")
        except RuntimeError as e:
            # Typical case: classifier shape mismatch due updated charset size.
            cur = model.state_dict()
            filtered = {k: v for k, v in ckpt_model.items() if k in cur and cur[k].shape == v.shape}
            model.load_state_dict(filtered, strict=False)
            did_partial_load = True
            print(f"[WARN] strict load failed, fallback to partial load: {e}")
            print(f"[INFO] partial loaded params: {len(filtered)}/{len(cur)} from {args.weights}")
        if args.resume_optimizer:
            if did_partial_load:
                print("[WARN] partial load active, skip optimizer/epoch resume.")
            elif "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if (not did_partial_load) and ("epoch" in ckpt):
                start_epoch = int(ckpt["epoch"]) + 1
            if args.epochs < start_epoch:
                args.epochs = start_epoch
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    print(f"[INFO] train samples={len(train_ds)} val samples={len(val_ds)} charset={len(charset)} device={device}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        pbar = tqdm(train_loader, desc=f"train {epoch}/{args.epochs}", leave=False)
        for images, targets, target_lengths, _ in pbar:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                logits = model(images)
                log_probs = logits.log_softmax(2)
                input_lengths = torch.full(
                    size=(images.size(0),),
                    fill_value=log_probs.size(0),
                    dtype=torch.long,
                    device=device,
                )
                loss = criterion(log_probs, targets, input_lengths, target_lengths)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            seen += images.size(0)
            pbar.set_postfix(loss=f"{running_loss / max(1, seen):.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, idx_to_char, blank_idx)
        print(f"[EPOCH {epoch}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_exact_acc={val_acc:.4f}")

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "charset": charset,
            "img_h": args.img_h,
            "img_w": args.img_w,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(ckpt, out_dir / "best.pt")

    print(f"[INFO] training done. best_val_exact_acc={best_acc:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train OCR model for plate text.")
    parser.add_argument("--data-root", type=str, default=str(ROOT / "prepared" / "ocr_mix"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "runs" / "lprnet"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--img-h", type=int, default=24)
    parser.add_argument("--img-w", type=int, default=96)
    parser.add_argument("--rnn-hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--weights", type=str, default="", help="optional checkpoint path for fine-tuning")
    parser.add_argument("--resume-optimizer", action="store_true", help="resume optimizer and epoch state from checkpoint")
    parser.add_argument("--train-manifest", type=str, default="", help="optional train manifest path")
    parser.add_argument("--val-manifest", type=str, default="", help="optional val manifest path")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
