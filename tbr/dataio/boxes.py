"""Unified boxes.json format and tight/full box derivation from ink extent.

boxes.json: {"items": [{id, image, text, category, tight_box, full_box}]}
  tight_box = simulated detector output (body band only, marks clipped)
  full_box  = GT ink bbox, used ONLY for the oracle upper bound
Multiple items may share an image (multi-line page); they become each other's neighbours.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import CFG, Box
from ..methods.adaptive import binarize_ink


@dataclass(frozen=True)
class Item:
    id: str
    image: Path
    text: str
    category: str
    tight_box: Box
    full_box: Box


def load_items(path: Path) -> list[Item]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Item(d["id"], path.parent / d["image"], d["text"], d.get("category", ""),
                 tuple(d["tight_box"]), tuple(d["full_box"])) for d in data["items"]]


def save_items(path: Path, items: list[dict]) -> None:
    path.write_text(json.dumps({"items": items}, ensure_ascii=False, indent=1), encoding="utf-8")


def ink_boxes(gray: np.ndarray, frac: float = CFG.body_row_frac) -> tuple[Box, Box] | None:
    """Return (tight_box, full_box) from ink: full = ink bbox; tight = full x-range with the
    longest contiguous band of rows whose ink count >= frac*max (the letter body)."""
    ink = binarize_ink(gray) > 0
    ys, xs = np.nonzero(ink)
    if len(ys) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rows = ink[:, x0:x1].sum(1)
    dense = rows >= frac * rows.max()
    best, start = (y0, y1), None
    best_len = 0
    for y in range(len(dense) + 1):
        if y < len(dense) and dense[y]:
            start = y if start is None else start
        elif start is not None:
            if y - start > best_len:
                best, best_len = (start, y), y - start
            start = None
    full = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
    tight = (int(x0), int(best[0]), int(x1 - x0), int(best[1] - best[0]))
    return tight, full
