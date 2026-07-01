#!/usr/bin/env python3
"""Lightweight tracking and rule-based violation detection."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


BBox = List[int]


def load_rule_config(path: str | Path | None) -> Dict[str, object]:
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def point_in_rect(x: float, y: float, rect: Optional[List[float]], width: int, height: int) -> bool:
    if not rect:
        return False
    x1, y1, x2, y2 = rect
    ax1, ay1, ax2, ay2 = x1 * width, y1 * height, x2 * width, y2 * height
    return ax1 <= x <= ax2 and ay1 <= y <= ay2


def crossing_stop_line(prev_y: float, curr_y: float, stop_line: Optional[List[float]], height: int, direction: str) -> bool:
    if not stop_line:
        return False
    line_y = ((stop_line[1] + stop_line[3]) * 0.5) * height
    if direction == "up":
        return prev_y > line_y >= curr_y
    return prev_y < line_y <= curr_y


def cosine_similarity(vec_a: Tuple[float, float], vec_b: Tuple[float, float]) -> float:
    ax, ay = vec_a
    bx, by = vec_b
    na = math.hypot(ax, ay)
    nb = math.hypot(bx, by)
    if na == 0 or nb == 0:
        return 1.0
    return (ax * bx + ay * by) / (na * nb)


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: BBox
    conf: float
    age_missed: int = 0
    history: List[Tuple[float, float]] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    plate_text: str = ""
    plate_conf: float = 0.0

    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


class SimpleTracker:
    def __init__(self, iou_thresh: float = 0.2, max_age: int = 8) -> None:
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, detections: Iterable[Dict[str, object]]) -> List[Track]:
        detections = [d for d in detections if d["class_name"] in {"vehicle", "person"}]
        matched_ids = set()
        used_dets = set()

        track_ids = sorted(self.tracks.keys())
        for track_id in track_ids:
            track = self.tracks[track_id]
            best_idx = None
            best_iou = 0.0
            for det_idx, det in enumerate(detections):
                if det_idx in used_dets or det["class_name"] != track.class_name:
                    continue
                iou = bbox_iou(track.bbox, det["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = det_idx
            if best_idx is not None and best_iou >= self.iou_thresh:
                det = detections[best_idx]
                track.bbox = det["bbox"]
                track.conf = float(det["conf"])
                track.age_missed = 0
                track.history.append(track.center())
                matched_ids.add(track_id)
                used_dets.add(best_idx)
            else:
                track.age_missed += 1

        for det_idx, det in enumerate(detections):
            if det_idx in used_dets:
                continue
            track = Track(
                track_id=self.next_id,
                class_name=str(det["class_name"]),
                bbox=list(det["bbox"]),
                conf=float(det["conf"]),
            )
            track.history.append(track.center())
            self.tracks[self.next_id] = track
            self.next_id += 1

        stale_ids = [tid for tid, tr in self.tracks.items() if tr.age_missed > self.max_age]
        for tid in stale_ids:
            del self.tracks[tid]

        return [self.tracks[tid] for tid in sorted(self.tracks.keys())]


class ViolationEngine:
    def __init__(self, config: Dict[str, object]) -> None:
        self.config = config or {}
        self.red_cfg = self.config.get("red_light_running", {})
        self.wrong_cfg = self.config.get("wrong_way", {})
        self.jay_cfg = self.config.get("jaywalking", {})

    def signal_state(self, detections: Iterable[Dict[str, object]]) -> str:
        state = "unknown"
        max_red = 0.0
        max_green = 0.0
        for det in detections:
            if det["class_name"] == "red_light":
                max_red = max(max_red, float(det["conf"]))
            elif det["class_name"] == "green_light":
                max_green = max(max_green, float(det["conf"]))
        if max_red >= max_green and max_red > 0:
            state = "red"
        elif max_green > 0:
            state = "green"
        return state

    def update(self, tracks: Iterable[Track], detections: Iterable[Dict[str, object]], frame_shape: Tuple[int, int]) -> List[Dict[str, object]]:
        height, width = frame_shape
        signal = self.signal_state(detections)
        events: List[Dict[str, object]] = []
        for track in tracks:
            if len(track.history) < 2:
                continue
            prev_center = track.history[-2]
            curr_center = track.history[-1]
            self._check_red_light(track, prev_center, curr_center, signal, width, height, events)
            self._check_wrong_way(track, width, height, events)
            self._check_jaywalking(track, curr_center, width, height, events)
        return events

    def _append_violation(self, track: Track, name: str, events: List[Dict[str, object]]) -> None:
        if name in track.violations:
            return
        track.violations.append(name)
        events.append(
            {
                "track_id": track.track_id,
                "class_name": track.class_name,
                "violation": name,
                "bbox": list(track.bbox),
            }
        )

    def _check_red_light(
        self,
        track: Track,
        prev_center: Tuple[float, float],
        curr_center: Tuple[float, float],
        signal: str,
        width: int,
        height: int,
        events: List[Dict[str, object]],
    ) -> None:
        if not self.red_cfg or not self.red_cfg.get("enabled", True):
            return
        if track.class_name != "vehicle" or signal != "red":
            return
        direction = str(self.red_cfg.get("direction", "down"))
        if not crossing_stop_line(prev_center[1], curr_center[1], self.red_cfg.get("stop_line"), height, direction):
            return
        if self.red_cfg.get("intersection_roi") and not point_in_rect(curr_center[0], curr_center[1], self.red_cfg.get("intersection_roi"), width, height):
            return
        self._append_violation(track, "red_light_running", events)

    def _check_wrong_way(self, track: Track, width: int, height: int, events: List[Dict[str, object]]) -> None:
        if not self.wrong_cfg or not self.wrong_cfg.get("enabled", True):
            return
        if track.class_name != "vehicle" or len(track.history) < 3:
            return
        start_x, start_y = track.history[0]
        end_x, end_y = track.history[-1]
        dx = end_x - start_x
        dy = end_y - start_y
        if math.hypot(dx, dy) < float(self.wrong_cfg.get("movement_threshold", 30.0)):
            return
        allowed = self.wrong_cfg.get("allowed_direction", [0.0, -1.0])
        cosine = cosine_similarity((dx, dy), (float(allowed[0]), float(allowed[1])))
        if cosine < float(self.wrong_cfg.get("min_cosine", -0.3)):
            self._append_violation(track, "wrong_way", events)

    def _check_jaywalking(
        self,
        track: Track,
        curr_center: Tuple[float, float],
        width: int,
        height: int,
        events: List[Dict[str, object]],
    ) -> None:
        if not self.jay_cfg or not self.jay_cfg.get("enabled", True):
            return
        if track.class_name != "person":
            return
        if len(track.history) < 3:
            return
        start_x, start_y = track.history[0]
        dx = curr_center[0] - start_x
        dy = curr_center[1] - start_y
        if math.hypot(dx, dy) < float(self.jay_cfg.get("movement_threshold", 15.0)):
            return
        in_road = point_in_rect(curr_center[0], curr_center[1], self.jay_cfg.get("road_roi"), width, height)
        in_crosswalk = point_in_rect(curr_center[0], curr_center[1], self.jay_cfg.get("crosswalk_roi"), width, height)
        if in_road and not in_crosswalk:
            self._append_violation(track, "jaywalking", events)
