#!/usr/bin/env python3
"""Leaf segmentation + diseased-pixel ratio severity estimator (mentor guidance)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SeverityResult:
    percent: float
    tier: str  # Healthy, Mild, Moderate, Severe
    leaf_pixels: int
    diseased_pixels: int
    overlay_bgr: np.ndarray

    def to_dict(self):
        return {
            "severity_percent": round(self.percent, 2),
            "severity_tier": self.tier,
            "leaf_pixels": int(self.leaf_pixels),
            "diseased_pixels": int(self.diseased_pixels),
        }


def _tier(pct: float, pred_is_healthy: bool = False) -> str:
    if pred_is_healthy and pct < 8:
        return "Healthy"
    if pct < 5:
        return "Healthy"
    if pct < 20:
        return "Mild"
    if pct < 45:
        return "Moderate"
    return "Severe"


def estimate_severity(image_bgr: np.ndarray, pred_is_healthy: bool = False) -> SeverityResult:
    """Segment leaf (HSV + Lab green/brown) and estimate lesion area fraction."""
    if image_bgr is None or image_bgr.size == 0:
        blank = np.zeros((224, 224, 3), np.uint8)
        return SeverityResult(0.0, "Healthy", 0, 0, blank)

    img = image_bgr.copy()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    # Green leaf tissue
    green = cv2.inRange(hsv, (25, 30, 30), (95, 255, 255))
    # Yellow / chlorotic
    yellow = cv2.inRange(hsv, (15, 40, 40), (35, 255, 255))
    # Brown / necrotic lesions
    brown = cv2.inRange(hsv, (0, 30, 15), (25, 255, 180))
    # Dark necrotic spots
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 80, 60))

    leaf = cv2.bitwise_or(green, yellow)
    leaf = cv2.bitwise_or(leaf, brown)
    # morphological cleanup
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_CLOSE, k, iterations=2)
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_OPEN, k, iterations=1)

    # keep largest component (the leaf)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(leaf, 8)
    if n > 1:
        # skip background 0
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        leaf = np.where(labels == idx, 255, 0).astype(np.uint8)

    diseased = cv2.bitwise_or(brown, dark)
    diseased = cv2.bitwise_and(diseased, leaf)
    diseased = cv2.morphologyEx(diseased, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    leaf_px = int(np.count_nonzero(leaf))
    dis_px = int(np.count_nonzero(diseased))
    pct = 100.0 * dis_px / leaf_px if leaf_px >= 200 else 0.0
    # If almost no leaf found, fall back to modest estimate from brown fraction of image
    if leaf_px < 200:
        pct = 0.0

    overlay = img.copy()
    color_leaf = np.zeros_like(overlay)
    color_dis = np.zeros_like(overlay)
    color_leaf[:, :] = (40, 180, 40)
    color_dis[:, :] = (20, 20, 220)
    overlay = np.where(leaf[:, :, None] > 0, cv2.addWeighted(overlay, 0.75, color_leaf, 0.25, 0), overlay)
    overlay = np.where(diseased[:, :, None] > 0, cv2.addWeighted(overlay, 0.45, color_dis, 0.55, 0), overlay)
    # contour
    cnts, _ = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 200, 0), 2)

    tier = _tier(pct, pred_is_healthy)
    cv2.putText(overlay, f"{tier}  {pct:.1f}% lesion area", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(overlay, f"{tier}  {pct:.1f}% lesion area", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 180), 2, cv2.LINE_AA)
    return SeverityResult(pct, tier, leaf_px, dis_px, overlay)


def estimate_from_path(path: str | Path, pred_is_healthy: bool = False, save_overlay: str | Path | None = None) -> SeverityResult:
    img = cv2.imread(str(path))
    res = estimate_severity(img, pred_is_healthy)
    if save_overlay:
        Path(save_overlay).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_overlay), res.overlay_bgr)
    return res
