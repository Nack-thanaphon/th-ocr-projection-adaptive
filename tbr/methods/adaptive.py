"""Proposed method: connected-component guided vertical extension."""
from collections.abc import Sequence

import cv2
import numpy as np

from ..config import Box
from .fixed import clamp


def binarize_ink(gray: np.ndarray) -> np.ndarray:
    """Otsu threshold; returns uint8 mask with ink=255 (assumes ink is the minority)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return 255 - bw if bw.mean() > 127 else bw


def _search_limits(box: Box, img_h: int, band: int, neighbors: Sequence[Box]) -> tuple[int, int]:
    """Band alpha*h above/below, clamped at midpoints to horizontally overlapping neighbour lines."""
    x, y, w, h = box
    lo, hi = max(0, y - band), min(img_h, y + h + band)
    for nx, ny, nw, nh in neighbors:
        if nx < x + w and x < nx + nw:
            if ny + nh <= y:
                lo = max(lo, (ny + nh + y) // 2)
            elif ny >= y + h:
                hi = min(hi, (y + h + ny) // 2)
    return lo, hi


def adaptive(box: Box, img_h: int, *, gray: np.ndarray, alpha: float = 0.2,
             neighbors: Sequence[Box] = (), **_) -> Box:
    """Extend top/bottom to include ink components (vowels/tone marks) that overlap the box
    horizontally inside the alpha*h search band."""
    x, y, w, h = box
    lo, hi = _search_limits(box, img_h, max(1, round(alpha * h)), neighbors)
    mask = binarize_ink(gray[lo:hi, x:x + w])
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    top, bot = y, y + h
    min_area = max(2, int(0.002 * h * h))
    for cx, cy, cw, ch, area in stats[1:]:
        if area < min_area or ch > 1.5 * h:   # noise / implausibly tall
            continue
        top, bot = min(top, lo + cy), max(bot, lo + cy + ch)
    return clamp((x, top - 1, w, bot - top + 2), img_h)
