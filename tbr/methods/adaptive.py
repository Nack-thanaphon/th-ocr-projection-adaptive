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


def _outer_limits(box: Box, img_h: int, band: int, neighbors: Sequence[Box]) -> tuple[int, int]:
    """Wider region for CC: up to ~1.0*h beyond the box (or band if larger), clamped by neighbour midpoints."""
    x, y, w, h = box
    cap = max(h, band)
    lo, hi = max(0, y - cap), min(img_h, y + h + cap)
    for nx, ny, nw, nh in neighbors:
        if nx < x + w and x < nx + nw:
            if ny + nh <= y:
                lo = max(lo, (ny + nh + y) // 2)
            elif ny >= y + h:
                hi = min(hi, (y + h + ny) // 2)
    return lo, hi


def adaptive_v1(box: Box, img_h: int, *, gray: np.ndarray, alpha: float = 0.2,
                neighbors: Sequence[Box] = (), **_) -> Box:
    """OLD: CC only inside the alpha*h band — tall marks taller than the band get clipped."""
    x, y, w, h = box
    lo, hi = _search_limits(box, img_h, max(1, round(alpha * h)), neighbors)
    mask = binarize_ink(gray[lo:hi, x:x + w])
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    top, bot = y, y + h
    min_area = max(2, int(0.002 * h * h))
    for cx, cy, cw, ch, area in stats[1:]:
        if area < min_area or ch > 1.5 * h:
            continue
        top, bot = min(top, lo + cy), max(bot, lo + cy + ch)
    return clamp((x, top - 1, w, bot - top + 2), img_h)


def adaptive(box: Box, img_h: int, *, gray: np.ndarray, alpha: float = 0.2,
             neighbors: Sequence[Box] = (), **_) -> Box:
    """Extend top/bottom to the FULL extent of ink components that touch the alpha*h band.

    alpha*h is only the band in which a mark must start/touch. Once a component intersects
    that band (or the box body, which is inside it), the box expands to cover the whole
    component — so tall tone marks are not clipped at the band edge.
    """
    x, y, w, h = box
    band = max(1, round(alpha * h))
    band_lo, band_hi = y - band, y + h + band
    outer_lo, outer_hi = _outer_limits(box, img_h, band, neighbors)
    if outer_hi <= outer_lo:
        return clamp(box, img_h)

    # Small horizontal margin so marks at the left/right edge aren't split across CCs.
    img_w = gray.shape[1]
    hm = max(2, round(0.02 * w))
    x0, x1 = max(0, x - hm), min(img_w, x + w + hm)

    mask = binarize_ink(gray[outer_lo:outer_hi, x0:x1])
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    top, bot = y, y + h
    min_area = max(2, int(0.002 * h * h))
    for _cx, cy, _cw, ch, area in stats[1:]:
        if area < min_area or ch > 1.5 * h:  # noise / implausibly tall
            continue
        c_top, c_bot = outer_lo + cy, outer_lo + cy + ch
        # Keep only components that touch the alpha band (includes the box body).
        if c_bot <= band_lo or c_top >= band_hi:
            continue
        top, bot = min(top, c_top), max(bot, c_bot)
    return clamp((x, top - 1, w, bot - top + 2), img_h)
