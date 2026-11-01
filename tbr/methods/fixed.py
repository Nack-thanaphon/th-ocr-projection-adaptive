"""Baselines: original tight box and fixed-ratio vertical padding."""
from ..config import Box


def clamp(box: Box, img_h: int) -> Box:
    x, y, w, h = box
    y0, y1 = max(0, y), min(img_h, y + h)
    return (x, y0, w, y1 - y0)


def asymmetric(box: Box, img_h: int, rt: float = 0.1, rb: float = 0.1, **_) -> Box:
    """Pad top by rt*h and bottom by rb*h."""
    x, y, w, h = box
    pt, pb = round(rt * h), round(rb * h)
    return clamp((x, y - pt, w, h + pt + pb), img_h)


def symmetric(box: Box, img_h: int, r: float = 0.1, **_) -> Box:
    """Pad top and bottom by r*h each."""
    return asymmetric(box, img_h, rt=r, rb=r)


def original(box: Box, img_h: int, **_) -> Box:
    """Keep detector box as-is."""
    return clamp(box, img_h)
