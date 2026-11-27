"""Slide-ready figures + RESULTS.md for out/rerun-20261112/. New file only."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.methods.adaptive import _outer_limits
from tbr.methods import METHODS
from scripts.craft_stress import build_conditions, det_proj, match
from scripts.rerun_heldout_v2 import split_of

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out/rerun-20261112"
FIG = OUT / "figures"
FAIL = ROOT / "out/craft-fail-20261112"
SARABUN = Path("/System/Library/AssetsV2/com_apple_MobileAsset_Font8/cf0dc8d3b09f9ba379660e591e82566e2b557949.asset/AssetData/Sarabun.ttc")

# Palette
NAVY = (31, 58, 104)
NAVY_2 = (45, 80, 140)
ACCENT = (196, 92, 38)
ACCENT_SOFT = (232, 150, 110)
GREEN = (45, 106, 79)
GREEN_SOFT = (198, 219, 208)
RED = (155, 44, 44)
RED_SOFT = (232, 200, 200)
MUTED = (92, 107, 122)
LINE = (208, 213, 221)
LIGHT = (232, 238, 246)
BG = (255, 255, 255)
INK = (28, 36, 48)
CRAFT_C = NAVY
OURS_C = ACCENT
PROJ_C = (61, 126, 168)
PAD_C = (110, 120, 132)
BAND_C = (31, 58, 104)

W = 1600
MARGIN = 56

IDX = {"regular": 0, "medium": 2, "semibold": 4, "bold": 6}


def font(size, weight="regular"):
    return ImageFont.truetype(
        str(SARABUN), size=size, index=IDX[weight],
        layout_engine=ImageFont.Layout.RAQM,
    )


def text_w(draw, s, f):
    return draw.textbbox((0, 0), s, font=f)[2]


def text_h(draw, s, f):
    b = draw.textbbox((0, 0), s, font=f)
    return b[3] - b[1]


def new_canvas(h, w=W, color=BG):
    im = Image.new("RGB", (w, h), color)
    return im, ImageDraw.Draw(im)


def save(im, name, y=None):
    FIG.mkdir(parents=True, exist_ok=True)
    if y is not None:
        im = im.crop((0, 0, im.width, min(im.height, int(y) + 20)))
    path = FIG / name
    im.save(path, "PNG", optimize=True)
    print("wrote", path, im.size)
    return path


def footer(draw, y, w=W, extra=""):
    f = font(15, "regular")
    msg = "Held-out n=30  ·  seed 42  ·  alpha=0.3  ·  Tesseract tha, PSM 7, OEM 1  ·  rerun 2026-11-12"
    if extra:
        msg = msg + "  ·  " + extra
    draw.text((MARGIN, y), msg, font=f, fill=MUTED)
    return y + 28


def title_block(draw, title, subtitle, y=28):
    ft = font(34, "bold")
    fs = font(20, "regular")
    draw.text((MARGIN, y), title, font=ft, fill=NAVY)
    y += 48
    # wrap subtitle
    maxw = W - 2 * MARGIN
    words = subtitle.split()
    line = ""
    for word in words:
        trial = (line + " " + word).strip()
        if text_w(draw, trial, fs) <= maxw:
            line = trial
        else:
            draw.text((MARGIN, y), line, font=fs, fill=MUTED)
            y += 28
            line = word
    if line:
        draw.text((MARGIN, y), line, font=fs, fill=MUTED)
        y += 28
    # accent rule
    draw.rectangle((MARGIN, y + 6, MARGIN + 80, y + 10), fill=ACCENT)
    return y + 24


def rounded(draw, xy, r, fill=None, outline=None, width=1):
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def pct4(x):
    return f"{x:.4f}"


def load_data():
    rows = json.loads((OUT / "per_line.json").read_text())
    summary = json.loads((OUT / "summary.json").read_text())
    return rows, summary


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def timing_by_condition(rows):
    out = {}
    for cond in ("clean", "tight"):
        sel = [r for r in rows if r["cond"] == cond]
        keys = {
            "craft_det_ms": [r["craft_det_ms"] for r in sel],
            "proj_det_ms": [r["proj_det_ms"] for r in sel],
            "refine_craft_adaptive_ms": [r["craft_adaptive"]["refine_ms"] for r in sel],
            "refine_proj_adaptive_ms": [r["proj_adaptive"]["refine_ms"] for r in sel],
            "ocr_craft_ms": [r["craft"]["ocr_ms"] for r in sel],
            "ocr_proj_adaptive_ms": [r["proj_adaptive"]["ocr_ms"] for r in sel],
            "corr_proj_adaptive_ms": [r["proj_adaptive"]["corr_ms"] for r in sel],
            "norm_proj_adaptive_ms": [r["proj_adaptive"]["norm_ms"] for r in sel],
        }
        out[cond] = {
            k: dict(median=round(median(v), 3), mean=round(sum(v) / len(v), 3),
                    min=round(min(v), 3), max=round(max(v), 3))
            for k, v in keys.items()
        }
    return out


METHODS_ORDER = [
    ("craft", "CRAFT"),
    ("craft_adaptive", "CRAFT + adaptive"),
    ("proj", "Projection"),
    ("proj_adaptive", "Projection + adaptive"),
    ("proj_symmetric", "Projection + symmetric"),
    ("proj_asymmetric", "Projection + asymmetric"),
]


def fig_table(rows, summary):
    im, d = new_canvas(1400)
    y = title_block(
        d, "Held-out results  ·  clean vs tight spacing",
        "Macro-average CER / WER on 30 held-out lines. Tight = three lines stacked with a 2 px gap. "
        "Better / worse / same is per-line CER against CRAFT on the same condition.",
    )
    by = summary["by"]
    # column layout
    x0 = MARGIN
    cols = [
        ("Method", 340),
        ("Clean CER", 150),
        ("Clean WER", 150),
        ("Tight CER", 150),
        ("Tight WER", 150),
        ("vs CRAFT clean", 200),
        ("vs CRAFT tight", 200),
    ]
    # compute remaining? 340+150*4+200*2=1340, plus margins 112 = 1452, leftover 148 — widen method
    header_h = 52
    row_h = 52
    table_w = sum(c[1] for c in cols)
    # header
    rounded(d, (x0, y, x0 + table_w, y + header_h), 8, fill=NAVY)
    fh = font(18, "semibold")
    fb = font(20, "bold")
    fr = font(20, "regular")
    fs = font(16, "regular")
    x = x0 + 16
    for i, (name, w) in enumerate(cols):
        d.text((x, y + 14), name, font=fh, fill=(255, 255, 255))
        x += w
    y += header_h

    # best CER per condition among the 6 methods
    best_clean = min(by[f"clean|{k}"]["cer"] for k, _ in METHODS_ORDER)
    best_tight = min(by[f"tight|{k}"]["cer"] for k, _ in METHODS_ORDER)

    def bws(cell):
        return f"{cell['better']} / {cell['worse']} / {cell['same']}"

    for i, (key, label) in enumerate(METHODS_ORDER):
        yy = y + i * row_h
        bg = LIGHT if key == "proj_adaptive" else (BG if i % 2 == 0 else (248, 249, 251))
        if i == 0:
            d.rectangle((x0, yy, x0 + table_w, yy + row_h), fill=bg)
        else:
            d.rectangle((x0, yy, x0 + table_w, yy + row_h), fill=bg)
        c = by[f"clean|{key}"]
        t = by[f"tight|{key}"]
        vals = [
            (label, NAVY if key != "proj_adaptive" else ACCENT, fb if key == "proj_adaptive" else fr),
            (pct4(c["cer"]), ACCENT if c["cer"] == best_clean else INK, fb if c["cer"] == best_clean else fr),
            (pct4(c["wer"]), INK, fr),
            (pct4(t["cer"]), ACCENT if t["cer"] == best_tight else INK, fb if t["cer"] == best_tight else fr),
            (pct4(t["wer"]), INK, fr),
            (bws(c["vs_craft"]), MUTED, fs),
            (bws(t["vs_craft"]), MUTED, fs),
        ]
        x = x0 + 16
        for (txt, col, fn), (_, w) in zip(vals, cols):
            d.text((x, yy + 14), txt, font=fn, fill=col)
            x += w
        d.line((x0, yy + row_h, x0 + table_w, yy + row_h), fill=LINE, width=1)

    y = y + 6 * row_h
    d.rounded_rectangle((x0, y - 6 * row_h, x0 + table_w, y), radius=8, outline=LINE, width=1)

    # second table: post-OCR on proposed pipeline
    y += 28
    d.text((MARGIN, y), "Projection + adaptive  ·  post-OCR (setting chosen on the 28 tune lines only)", font=font(22, "semibold"), fill=NAVY)
    y += 40
    cols2 = [
        ("Variant", 400),
        ("Clean CER", 180),
        ("Clean WER", 180),
        ("Tight CER", 180),
        ("Tight WER", 180),
        ("Lines changed", 220),
    ]
    tw = sum(c[1] for c in cols2)
    rounded(d, (x0, y, x0 + tw, y + 48), 8, fill=NAVY)
    x = x0 + 16
    for name, w in cols2:
        d.text((x, y + 12), name, font=fh, fill=(255, 255, 255))
        x += w
    y += 48
    variants = [
        ("Raw OCR", "cer", "wer", None, None),
        ("+ normalize only (compose sara am)", "cer_norm", "wer_norm", "changed_norm", "proj_adaptive_norm_vs_raw"),
        ("+ normalize + spell (minlen=5)", "cer_corr", "wer_corr", "changed_corr", "proj_adaptive_corr_vs_raw"),
    ]
    pa_c = by["clean|proj_adaptive"]
    pa_t = by["tight|proj_adaptive"]
    for i, (label, ck, wk, ch, tag) in enumerate(variants):
        yy = y + i * 48
        bg = LIGHT if i == 1 else (BG if i % 2 == 0 else (248, 249, 251))
        d.rectangle((x0, yy, x0 + tw, yy + 48), fill=bg)
        changed = "—" if ch is None else f"clean {pa_c[ch]}   tight {pa_t[ch]}"
        vals = [label, pct4(pa_c[ck]), pct4(pa_c[wk]), pct4(pa_t[ck]), pct4(pa_t[wk]), changed]
        # Highlight only CER cells that improved vs raw.
        cer_clean_best = i == 1
        x = x0 + 16
        for j, (txt, (_, w)) in enumerate(zip(vals, cols2)):
            col = INK
            fn = fr
            if i == 1 and j in (1, 3):  # clean/tight CER of normalize-only
                col = ACCENT
                fn = fb
            if j == 0 and i == 1:
                col = ACCENT
                fn = fb
            d.text((x, yy + 12), txt, font=fn, fill=col)
            x += w
    d.rounded_rectangle((x0, y, x0 + tw, y + 3 * 48), radius=8, outline=LINE, width=1)
    y += 3 * 48 + 20
    d.text((MARGIN, y), "Bold accent = lowest CER in that column.  vs CRAFT = better / worse / same lines.  Normalize-only is the only post-OCR step that does not hurt a proper noun.", font=fs, fill=MUTED)
    y += 28
    footer(d, y)
    # crop to content
    bbox_h = y + 40
    return save(im, "results_table_clean_tight.png", y=bbox_h-20)


def fig_bars(rows, summary):
    im, d = new_canvas(1200)
    y = title_block(
        d, "Character error rate by method",
        "Lower is better. Grouped bars: clean (navy) vs tight 2 px spacing (accent). Held-out n=30.",
    )
    by = summary["by"]
    labels = [lab for _, lab in METHODS_ORDER]
    keys = [k for k, _ in METHODS_ORDER]
    clean = [by[f"clean|{k}"]["cer"] for k in keys]
    tight = [by[f"tight|{k}"]["cer"] for k in keys]
    ymax = 0.70  # 0.6132 is the max among these
    plot_x0 = 140
    plot_x1 = W - MARGIN
    plot_y0 = y + 10
    plot_y1 = 720
    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0
    # y grid
    fl = font(16, "regular")
    for g in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        yy = plot_y1 - int(g / ymax * plot_h)
        d.line((plot_x0, yy, plot_x1, yy), fill=LINE, width=1)
        lab = f"{g:.1f}"
        d.text((plot_x0 - 12 - text_w(d, lab, fl), yy - 10), lab, font=fl, fill=MUTED)
    d.line((plot_x0, plot_y0, plot_x0, plot_y1), fill=NAVY, width=2)
    d.line((plot_x0, plot_y1, plot_x1, plot_y1), fill=NAVY, width=2)
    d.text((36, plot_y0 + plot_h // 2 - 40), "CER", font=font(18, "semibold"), fill=NAVY)

    n = len(keys)
    group_w = plot_w / n
    bar_w = int(group_w * 0.32)
    gap = 8
    fv = font(15, "semibold")
    fx = font(16, "medium")
    for i, (lab, c, t) in enumerate(zip(labels, clean, tight)):
        cx = plot_x0 + int((i + 0.5) * group_w)
        x1 = cx - gap // 2 - bar_w
        x2 = cx + gap // 2
        h1 = int(c / ymax * plot_h)
        h2 = int(t / ymax * plot_h)
        d.rectangle((x1, plot_y1 - h1, x1 + bar_w, plot_y1), fill=NAVY)
        d.rectangle((x2, plot_y1 - h2, x2 + bar_w, plot_y1), fill=ACCENT)
        # labels on bars
        s1, s2 = f"{c:.3f}", f"{t:.3f}"
        d.text((x1 + bar_w // 2 - text_w(d, s1, fv) // 2, plot_y1 - h1 - 22), s1, font=fv, fill=NAVY)
        d.text((x2 + bar_w // 2 - text_w(d, s2, fv) // 2, plot_y1 - h2 - 22), s2, font=fv, fill=ACCENT)
        # rotated-ish method label: wrap to 2 lines
        parts = lab.split(" + ")
        if len(parts) == 2:
            l1, l2 = parts[0], "+ " + parts[1]
        else:
            l1, l2 = lab, ""
        tw = max(text_w(d, l1, fx), text_w(d, l2, fx) if l2 else 0)
        d.text((cx - tw // 2, plot_y1 + 12), l1, font=fx, fill=INK)
        if l2:
            d.text((cx - text_w(d, l2, fx) // 2, plot_y1 + 32), l2, font=fx, fill=MUTED)

    # legend
    lx, ly = plot_x1 - 280, plot_y0 + 8
    rounded(d, (lx, ly, lx + 260, ly + 70), 8, fill=BG, outline=LINE, width=1)
    d.rectangle((lx + 16, ly + 16, lx + 40, ly + 36), fill=NAVY)
    d.text((lx + 50, ly + 14), "Clean", font=font(18, "medium"), fill=INK)
    d.rectangle((lx + 16, ly + 42, lx + 40, ly + 62), fill=ACCENT)
    d.text((lx + 50, ly + 40), "Tight (2 px gap)", font=font(18, "medium"), fill=INK)

    y = plot_y1 + 70
    y = footer(d, y)
    return save(im, "bar_cer_clean_vs_tight.png", y=y)


def fig_latency_ram(rows, summary):
    im, d = new_canvas(1000)
    y = title_block(
        d, "Detection latency and peak memory",
        "Left: median milliseconds per line on the clean held-out set, log scale. "
        "Right: peak RSS of this rerun (macOS ru_maxrss). Almost all of the RAM is torch / CRAFT.",
    )
    T = summary["timing_by_condition"]["clean"]
    craft = T["craft_det_ms"]["median"]
    proj = T["proj_det_ms"]["median"]
    refn = T["refine_proj_adaptive_ms"]["median"]
    ram = summary["memory_MB"]["peak_MB"]
    ram_warm = summary["memory_MB"]["after_warmup_MB"]

    # LEFT panel: log bars
    panel_y0 = y
    left_x0, left_x1 = MARGIN, 980
    right_x0, right_x1 = 1040, W - MARGIN
    d.text((left_x0, panel_y0), "Median latency  ·  clean  ·  ms / line", font=font(22, "semibold"), fill=NAVY)
    plot_y0 = panel_y0 + 50
    plot_y1 = 620
    plot_x0 = left_x0 + 260
    plot_x1 = left_x1
    # log scale from 0.03 to 100
    lo, hi = math.log10(0.03), math.log10(100)

    def x_of(v):
        return plot_x0 + int((math.log10(max(v, 0.03)) - lo) / (hi - lo) * (plot_x1 - plot_x0))

    fl = font(15, "regular")
    for tick in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100):
        xx = x_of(tick)
        d.line((xx, plot_y0, xx, plot_y1), fill=LINE, width=1)
        lab = str(tick) if tick >= 1 else f"{tick:g}"
        d.text((xx - text_w(d, lab, fl) // 2, plot_y1 + 8), lab, font=fl, fill=MUTED)
    d.line((plot_x0, plot_y1, plot_x1, plot_y1), fill=NAVY, width=2)
    d.text((plot_x0, plot_y1 + 32), "milliseconds per line  (log scale)", font=fl, fill=MUTED)

    items = [
        ("CRAFT detection", craft, NAVY),
        ("Projection detection", proj, PROJ_C),
        ("Adaptive refinement", refn, ACCENT),
    ]
    row_h = 90
    fv = font(28, "bold")
    fn = font(20, "medium")
    for i, (lab, val, col) in enumerate(items):
        yy = plot_y0 + 20 + i * row_h
        d.text((left_x0, yy + 16), lab, font=fn, fill=INK)
        x1 = x_of(val)
        rounded(d, (plot_x0, yy + 10, x1, yy + 52), 8, fill=col)
        tag = f"{val:.2f} ms"
        # place label to the right of the bar if room, else inside
        if x1 + 16 + text_w(d, tag, fv) < plot_x1:
            d.text((x1 + 12, yy + 12), tag, font=fv, fill=col)
        else:
            d.text((x1 - 16 - text_w(d, tag, fv), yy + 12), tag, font=fv, fill=(255, 255, 255))

    # RIGHT panel: RAM
    d.text((right_x0, panel_y0), "Peak RAM", font=font(22, "semibold"), fill=NAVY)
    # big number
    big = font(64, "bold")
    ram_s = f"{ram/1024:.2f} GB"
    d.text((right_x0, panel_y0 + 70), ram_s, font=big, fill=NAVY)
    d.text((right_x0, panel_y0 + 150), f"{ram:.1f} MB peak RSS", font=font(20, "regular"), fill=MUTED)

    # stacked bar CRAFT warmup vs rest
    bar_x0, bar_x1 = right_x0, right_x1
    bar_y0, bar_y1 = panel_y0 + 220, panel_y0 + 280
    frac = ram_warm / ram
    mid = bar_x0 + int(frac * (bar_x1 - bar_x0))
    rounded(d, (bar_x0, bar_y0, bar_x1, bar_y1), 10, fill=LIGHT)
    d.rectangle((bar_x0, bar_y0, mid, bar_y1), fill=NAVY)
    # redraw rounded left cap
    d.rounded_rectangle((bar_x0, bar_y0, mid + 8, bar_y1), radius=10, fill=NAVY)
    d.rectangle((mid - 4, bar_y0, mid, bar_y1), fill=NAVY)
    d.text((right_x0, bar_y1 + 16), f"After CRAFT warmup already {ram_warm:.1f} MB", font=font(18, "medium"), fill=NAVY)
    d.text((right_x0, bar_y1 + 46), "The remaining growth is still mostly the\nCRAFT / torch process, not refinement\nor Tesseract (correction < 0.1 ms median).", font=font(18, "regular"), fill=MUTED)

    # previous-run note
    note = font(16, "regular")
    d.text((right_x0, 560), "Previous run (word-assembly):", font=font(16, "semibold"), fill=MUTED)
    d.text((right_x0, 584), "40.3 ms CRAFT  ·  0.22 + 0.20 ms", font=note, fill=MUTED)
    d.text((right_x0, 606), "peak 1.61 GB. Timing varies by load;", font=note, fill=MUTED)
    d.text((right_x0, 628), "CER / WER reproduced exactly.", font=note, fill=MUTED)

    y = 680
    y = footer(d, y, extra="latency = clean held-out median")
    return save(im, "latency_ram.png", y=y)


def fig_scatter(rows, summary):
    im, d = new_canvas(1100)
    y = title_block(
        d, "Per-line CER  ·  CRAFT vs Projection + adaptive",
        "Each point is one held-out line. Points below the diagonal are better under Projection + adaptive. "
        "CER can exceed 1 when the hypothesis is much longer than the reference.",
    )
    panels = [("clean", "Clean"), ("tight", "Tight (2 px gap)")]
    axis = 1.85
    panel_w = 700
    plot_h = 560
    gap = 48
    top = y
    fl = font(14, "regular")
    ft = font(22, "semibold")
    fs = font(16, "regular")
    bottoms = []
    for pi, (cond, title) in enumerate(panels):
        x0 = MARGIN + 30 + pi * (panel_w + gap)
        x1 = x0 + 600
        y0 = top + 70
        y1 = y0 + plot_h
        bws = summary["by"][f"{cond}|proj_adaptive"]["vs_craft"]
        d.text((x0, top), title, font=ft, fill=NAVY)
        d.text((x0 + 200, top + 4), f"better {bws['better']}   worse {bws['worse']}   same {bws['same']}", font=fs, fill=MUTED)
        ticks = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
        for tick in ticks:
            xx = x0 + int((tick / axis) * (x1 - x0))
            yy = y1 - int((tick / axis) * (y1 - y0))
            d.line((xx, y0, xx, y1), fill=LINE, width=1)
            d.line((x0, yy, x1, yy), fill=LINE, width=1)
            lab = f"{tick:g}"
            d.text((xx - text_w(d, lab, fl) // 2, y1 + 8), lab, font=fl, fill=MUTED)
            d.text((x0 - 10 - text_w(d, lab, fl), yy - 8), lab, font=fl, fill=MUTED)
        d.line((x0, y0, x0, y1), fill=NAVY, width=2)
        d.line((x0, y1, x1, y1), fill=NAVY, width=2)
        d.line((x0, y1, x1, y0), fill=(170, 176, 184), width=2)
        for r in [r for r in rows if r["cond"] == cond]:
            cx = r["craft"]["cer"]
            px = r["proj_adaptive"]["cer"]
            xx = x0 + int((cx / axis) * (x1 - x0))
            yy = y1 - int((px / axis) * (y1 - y0))
            if px < cx - 1e-9:
                col = GREEN
            elif px > cx + 1e-9:
                col = RED
            else:
                col = NAVY
            d.ellipse((xx - 7, yy - 7, xx + 7, yy + 7), fill=col, outline=(255, 255, 255), width=1)
        d.text((x0, y1 + 32), "CRAFT CER", font=font(16, "medium"), fill=MUTED)
        d.text((x0, y0 - 26), "Projection + adaptive CER", font=font(16, "medium"), fill=MUTED)
        bottoms.append(y1 + 32)
    # legend well below both x-axes
    ly = max(bottoms) + 28
    lx = MARGIN
    for col, lab, dx in ((GREEN, "Better  (ours lower CER)", 0), (RED, "Worse", 320), (NAVY, "Same", 460)):
        d.ellipse((lx + dx, ly, lx + dx + 16, ly + 16), fill=col)
        d.text((lx + dx + 24, ly - 4), lab, font=font(18, "regular"), fill=INK)
    y = ly + 36
    y = footer(d, y)
    return save(im, "per_line_scatter.png", y=y)


def to_rgb(arr):
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(arr)


def scale_to_width(im, width):
    h = int(im.height * (width / im.width))
    return im.resize((width, h), Image.Resampling.LANCZOS)


def box_xy(box, scale=1, ox=0, oy=0, pad=0):
    x, y, w, h = box
    return (ox + x * scale - pad, oy + y * scale - pad,
            ox + (x + w) * scale + pad, oy + (y + h) * scale + pad)


def fig_method_alpha_h(rows, summary):
    """Two-panel diagram: clean pdf_enth_5 (CRAFT) + tight page with midline cap."""
    # rebuild tight page containing pdf_enth_1
    items = [it for it in load_items(CFG.datasets["thai-ocr-evaluation"]) if it.text.strip()]
    conds = build_conditions(items)
    page = None
    target = None
    for pg in conds["tight"]:
        for it, full, tight in pg["lines"]:
            if it.id == "pdf_enth_1":
                page = pg
                target = it
                break
    assert page is not None
    g = page["gray"]
    H, Wg = g.shape
    bs = det_proj(g)
    boxes = {i.id: match(bs, full, H, Wg) for i, full, _ in page["lines"]}
    b0 = boxes[target.id]
    nbs = [v for k, v in boxes.items() if k != target.id and v]
    ba = METHODS["adaptive"](b0, H, gray=g, neighbors=nbs, alpha=0.3)
    ba_free = METHODS["adaptive"](b0, H, gray=g, neighbors=[], alpha=0.3)
    band = max(1, round(0.3 * b0[3]))
    olo, ohi = _outer_limits(b0, H, band, nbs)

    # clean example
    rec = next(r for r in rows if r["cond"] == "clean" and r["line_id"] == "pdf_enth_5")
    g_clean = cv2.imread(str(OUT / "examples/clean_pdf_enth_5_page.png"), cv2.IMREAD_GRAYSCALE)
    b_craft = rec["craft"]["box"]
    b_ad = rec["craft_adaptive"]["box"]
    band_c = max(1, round(0.3 * b_craft[3]))

    im, d = new_canvas(1400)
    y = title_block(
        d, "Adaptive alpha·h box refinement",
        "alpha·h is only a search band: a mark must touch this band. The box then expands to the full connected component, "
        "and is capped at the midline between neighbouring lines so stacked lines do not merge.",
    )

    def annotate_image(gray, boxes_spec, panel_x, panel_y, panel_w, caption, legend_items):
        # boxes_spec: list of (box, color, width, kind) kind in {rect, band, dash}
        img = to_rgb(gray)
        # add a little white pad
        pad = 12
        canvas = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), (255, 255, 255))
        canvas.paste(img, (pad, pad))
        scaled = scale_to_width(canvas, panel_w)
        s = scaled.width / canvas.width
        overlay = Image.new("RGBA", scaled.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for box, color, width, kind in boxes_spec:
            xy = box_xy(box, scale=s, ox=pad * s, oy=pad * s)
            if kind == "band":
                od.rectangle(xy, fill=color + (55,))
            elif kind == "fill":
                od.rectangle(xy, fill=color + (45,), outline=color + (230,), width=max(2, width))
            elif kind == "dash":
                x0, y0, x1, y1 = xy
                # horizontal dashed line at mid y (y0==y1 approximately) — use top of box as the line
                yline = int((y0 + y1) / 2) if abs(y1 - y0) < 4 else int(y0)
                x = int(x0)
                while x < x1:
                    od.line((x, yline, min(x + 14, x1), yline), fill=color + (230,), width=width)
                    x += 22
            else:
                od.rectangle(xy, outline=color + (255,), width=width)
        composed = Image.alpha_composite(scaled.convert("RGBA"), overlay).convert("RGB")
        im.paste(composed, (panel_x, panel_y))
        # frame
        d.rectangle((panel_x, panel_y, panel_x + composed.width, panel_y + composed.height), outline=LINE, width=1)
        return composed.height

    # LEFT panel — clean pdf_enth_5, cropped tightly around the boxes
    left_x, left_w = MARGIN, 740
    d.text((left_x, y), "A   Clean line   ·   CRAFT box on “ความเสี่ยงของ NCDs”", font=font(20, "semibold"), fill=NAVY)
    y_img = y + 36
    bx, by, bw, bh = b_craft
    band_box = (bx, by - band_c, bw, bh + 2 * band_c)
    y0c = max(0, min(b_ad[1], by - band_c) - 10)
    y1c = min(g_clean.shape[0], max(b_ad[1] + b_ad[3], by + bh + band_c) + 10)
    g_left = g_clean[y0c:y1c, :]

    def shy(box):
        x, yy, w, h = box
        return (x, yy - y0c, w, h)

    h_left = annotate_image(
        g_left,
        [
            (shy(band_box), BAND_C, 0, "band"),
            (shy(b_craft), CRAFT_C, 5, "rect"),
            (shy(b_ad), ACCENT, 5, "rect"),
        ],
        left_x, y_img, left_w,
        "", [],
    )
    # captions under left
    ly = y_img + h_left + 16
    # custom legend left
    lx = left_x
    for col, lab, kind in (
        (NAVY, "CRAFT detector box", "rect"),
        (ACCENT, "Expanded box (covers the whole component)", "rect"),
        (NAVY, f"alpha·h search band  (alpha=0.3, {band_c} px)", "band"),
    ):
        if kind == "band":
            d.rectangle((lx, ly + 4, lx + 28, ly + 20), fill=LIGHT, outline=NAVY)
        else:
            d.rectangle((lx, ly + 2, lx + 28, ly + 22), outline=col, width=3)
        d.text((lx + 38, ly), lab, font=font(16, "regular"), fill=INK)
        ly += 26

    # RIGHT panel — tight page with cap
    right_x, right_w = 860, 680
    d.text((right_x, y), "B   Tight page   ·   midline cap on the middle line", font=font(20, "semibold"), fill=NAVY)
    # For the tight page, show all three proj boxes, midlines, and the uncapped ghost
    specs = []
    # midlines as dashed lines across the page width, at (n_bot + y)/2
    x, yy, w, h = b0
    for nx, ny, nw, nh in nbs:
        if nx < x + w and x < nx + nw:
            if ny + nh <= yy:
                mid = (ny + nh + yy) // 2
                specs.append(((0, mid, Wg, 0), RED, 3, "dash"))
            elif ny >= yy + h:
                mid = (yy + h + ny) // 2
                specs.append(((0, mid, Wg, 0), RED, 3, "dash"))
    # uncapped ghost as a translucent fill so the spill is obvious
    specs.append((tuple(int(v) for v in ba_free), RED, 2, "fill"))
    specs.append((b0, PROJ_C, 3, "rect"))
    specs.append((tuple(int(v) for v in ba), ACCENT, 4, "rect"))
    # alpha band
    band_box_t = (x, yy - band, w, h + 2 * band)
    specs = [(band_box_t, BAND_C, 0, "band")] + specs
    h_right = annotate_image(g, specs, right_x, y_img, right_w, "", [])

    ry = y_img + h_right + 16
    for kind, col, lab in (
        ("rect", PROJ_C, "Projection box (middle line)"),
        ("rect", ACCENT, "Expanded box, capped at midlines"),
        ("fill", RED, "Without the cap — would spill into neighbours"),
        ("dash", RED, "Midline cap between neighbouring lines"),
    ):
        if kind == "dash":
            for k in range(3):
                d.line((right_x + k * 10, ry + 12, right_x + k * 10 + 6, ry + 12), fill=col, width=3)
        elif kind == "fill":
            d.rectangle((right_x, ry + 2, right_x + 28, ry + 22), fill=RED_SOFT, outline=col, width=2)
        else:
            d.rectangle((right_x, ry + 2, right_x + 28, ry + 22), outline=col, width=3)
        d.text((right_x + 38, ry), lab, font=font(16, "regular"), fill=INK)
        ry += 26

    # footnote
    y_end = max(ly, ry) + 12
    d.text((MARGIN, y_end),
           "Left: the upper band catches the tall marks on “ความเสี่ยง” / “NCDs”, then the box grows to the whole component — not only to the band edge.  "
           "Right: the same rule on a 2 px-gap page; midlines stop the expansion.",
           font=font(16, "regular"), fill=MUTED)
    y_end += 36
    y_end = footer(d, y_end)
    return save(im, "method_alpha_h.png", y=y_end)


def fig_examples(rows):
    """example_pdf_enth_5.png and example_real_5.png from the clean condition."""
    paths = []
    specs = [
        ("pdf_enth_5", "example_pdf_enth_5.png",
         "A line where expanding the box helps  ·  pdf_enth_5",
         "Ground truth: ความเสี่ยงของ NCDs. CRAFT cuts the tall marks; CRAFT + adaptive recovers more of “NCDs”. "
         "Projection + adaptive also expands the box but Tesseract still misreads the Latin token on this line."),
        ("real_5", "example_real_5.png",
         "Word correction breaks a proper noun  ·  real_5",
         "Every detector already reads ไอแอพพ์เทคโนโลยี correctly (CER 0). PyThaiNLP spell.correct then changes ไอแอพพ์ → ไออพพะ. "
         "This is why we keep normalize-only and drop the spell step."),
    ]
    for lid, fname, title, subtitle in specs:
        rec = next(r for r in rows if r["cond"] == "clean" and r["line_id"] == lid)
        page = cv2.imread(str(OUT / f"examples/clean_{lid}_page.png"), cv2.IMREAD_GRAYSCALE)
        im, d = new_canvas(1400)
        y = title_block(d, title, subtitle)
        # image with boxes
        img_w = W - 2 * MARGIN
        b_c = rec["craft"]["box"]
        b_ca = rec["craft_adaptive"]["box"]
        b_p = rec["proj"]["box"]
        b_pa = rec["proj_adaptive"]["box"]
        img = to_rgb(page)
        pad = 16
        canvas = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), (255, 255, 255))
        canvas.paste(img, (pad, pad))
        scaled = scale_to_width(canvas, img_w)
        s = scaled.width / canvas.width
        overlay = Image.new("RGBA", scaled.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        # draw CRAFT and ours (proj+adaptive); also craft+adaptive as dashed? 
        # Use CRAFT navy, CRAFT+adaptive green, proj+adaptive accent
        for box, color, width in (
            (b_c, CRAFT_C, 4),
            (b_ca, GREEN, 3),
            (b_pa, ACCENT, 4),
        ):
            od.rectangle(box_xy(box, scale=s, ox=pad * s, oy=pad * s), outline=color + (255,), width=width)
        composed = Image.alpha_composite(scaled.convert("RGBA"), overlay).convert("RGB")
        im.paste(composed, (MARGIN, y))
        d.rectangle((MARGIN, y, MARGIN + composed.width, y + composed.height), outline=LINE, width=1)
        y += composed.height + 16
        # legend
        lx = MARGIN
        for col, lab in ((NAVY, "CRAFT box"), (GREEN, "CRAFT + adaptive"), (ACCENT, "Projection + adaptive")):
            d.rectangle((lx, y, lx + 28, y + 18), outline=col, width=3)
            d.text((lx + 36, y - 2), lab, font=font(16, "regular"), fill=INK)
            lx += 280
        y += 36

        # readout table
        rows_t = [
            ("Ground truth", rec["gt"], "—", "—", NAVY),
            ("CRAFT", rec["craft"]["hyp"], pct4(rec["craft"]["cer"]), pct4(rec["craft"]["wer"]), NAVY),
            ("CRAFT + adaptive", rec["craft_adaptive"]["hyp"], pct4(rec["craft_adaptive"]["cer"]), pct4(rec["craft_adaptive"]["wer"]), GREEN),
            ("Projection + adaptive", rec["proj_adaptive"]["hyp"], pct4(rec["proj_adaptive"]["cer"]), pct4(rec["proj_adaptive"]["wer"]), ACCENT),
        ]
        if lid == "real_5":
            rows_t.append(("+ spell correct (any detector)", rec["proj_adaptive"]["hyp_corr"],
                           pct4(rec["proj_adaptive"]["cer_corr"]), pct4(rec["proj_adaptive"]["wer_corr"]), RED))
        cols = [("Source", 340), ("Read text", 740), ("CER", 140), ("WER", 140)]
        tw = sum(c[1] for c in cols)
        rounded(d, (MARGIN, y, MARGIN + tw, y + 44), 8, fill=NAVY)
        x = MARGIN + 16
        for name, w in cols:
            d.text((x, y + 10), name, font=font(17, "semibold"), fill=(255, 255, 255))
            x += w
        y += 44
        fr = font(20, "regular")
        fb = font(20, "medium")
        for i, (src, hyp, cer, wer, col) in enumerate(rows_t):
            yy = y + i * 48
            bg = LIGHT if i == 0 else (255, 255, 255) if i % 2 else (248, 249, 251)
            if "spell" in src:
                bg = (252, 236, 236)
            d.rectangle((MARGIN, yy, MARGIN + tw, yy + 48), fill=bg)
            vals = [src, hyp, cer, wer]
            x = MARGIN + 16
            for j, (txt, (_, w)) in enumerate(zip(vals, cols)):
                fill = col if j == 0 else INK
                # CER highlight
                if j >= 2 and txt not in ("—",) and src != "Ground truth":
                    try:
                        if float(txt) == 0.0:
                            fill = GREEN
                    except ValueError:
                        pass
                d.text((x, yy + 12), txt, font=fb if j == 1 else fr, fill=fill)
                x += w
        d.rounded_rectangle((MARGIN, y, MARGIN + tw, y + 48 * len(rows_t)), radius=8, outline=LINE, width=1)
        y += 48 * len(rows_t) + 20
        y = footer(d, y)
        paths.append(save(im, fname, y=y))
    return paths


def fig_craft_fail():
    flags = list(csv.DictReader(open(FAIL / "flags.csv")))
    stats = json.loads((FAIL / "stats.json").read_text())
    # page snippet of the name list
    page = Image.open(FAIL / "pages/rk140000_p2_dpi150.png").convert("RGB")
    # focus on a vertical range covering several clipped numerals (lines 12-17 ~ y 780-1060)
    y0, y1 = 730, 1110
    crop = page.crop((0, y0, page.width, min(page.height, y1)))
    # draw boxes from flags whose craft box overlaps this window
    overlay = Image.new("RGBA", crop.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    import ast
    n_drawn = 0
    for r in flags:
        if r["id"].startswith("rk140000_p2_dpi150"):
            cb = ast.literal_eval(r["craft_box"])
            lb = ast.literal_eval(r["line_box"])
            # convert to crop coords
            def conv(box):
                x, y, w, h = box
                return (x, y - y0, x + w, y + h - y0)
            cxy, lxy = conv(cb), conv(lb)
            # skip if completely outside
            if cxy[3] < 0 or cxy[1] > crop.height:
                continue
            if r["flag_type"] == "clipped":
                od.rectangle(cxy, outline=ACCENT + (255,), width=2)
                od.rectangle(lxy, outline=NAVY + (255,), width=2)
                # mark the left-side clip zone (line box x0 to craft x0)
                if lb[0] < cb[0]:
                    od.rectangle((lxy[0], lxy[1] - 4, cxy[0], lxy[3] + 4), fill=RED + (70,))
                n_drawn += 1
            else:
                od.rectangle(cxy, outline=PROJ_C + (200,), width=1)
    composed = Image.alpha_composite(crop.convert("RGBA"), overlay).convert("RGB")
    # scale up (page is only 433px wide)
    composed = scale_to_width(composed, 620)

    im, d = new_canvas(1400)
    y = title_block(
        d, "CRAFT crop-failure screen  ·  public Thai documents",
        "A second candidate set, not yet scored: 190 lines from the Royal Gazette and a Bank of Thailand report, "
        "at 150 dpi, 72 dpi, and a tight 150 dpi variant. No ground truth yet, so no CER is reported.",
    )
    d.text((MARGIN, y), "Royal Gazette name list  ·  150 dpi  ·  navy = line band, accent = CRAFT box, red tint = ink left of the box",
           font=font(16, "regular"), fill=MUTED)
    y += 30
    im.paste(composed, (MARGIN, y))
    d.rectangle((MARGIN, y, MARGIN + composed.width, y + composed.height), outline=LINE, width=1)
    img_bottom = y + composed.height

    # also paste a close-up qa_clip
    clip = Image.open(FAIL / "qa_clip/rk140000_p2_dpi150_17_clippx.png").convert("RGB")
    clip = scale_to_width(clip, 620)
    cy = img_bottom + 16
    im.paste(clip, (MARGIN, cy))
    d.rectangle((MARGIN, cy, MARGIN + clip.width, cy + clip.height), outline=LINE, width=1)
    d.text((MARGIN, cy + clip.height + 8), "Close-up of one flagged line: the missed ink is the Thai numeral on the left, not an upper/lower vowel or tone mark.",
           font=font(16, "regular"), fill=MUTED)

    # stats panel on the right
    rx = 760
    ry = y
    rounded(d, (rx, ry, W - MARGIN, ry + 520), 12, fill=LIGHT)
    d.text((rx + 28, ry + 20), "Flag statistics", font=font(24, "bold"), fill=NAVY)
    ov = stats["overall"]
    items = [
        ("Lines screened", f"{ov['n']}"),
        ("Flagged as clipped", f"{ov['clipped']}  ({ov['clipped_rate']*100:.1f}%)"),
        ("Merged lines", f"{ov['merged']}"),
        ("Undetected", f"{ov['undetected']}"),
        ("OK under the criterion", f"{ov['ok']}"),
    ]
    yy = ry + 70
    for lab, val in items:
        d.text((rx + 28, yy), lab, font=font(18, "regular"), fill=MUTED)
        d.text((rx + 28 + 300, yy), val, font=font(22, "bold"), fill=NAVY)
        yy += 42
    d.line((rx + 28, yy, W - MARGIN - 28, yy), fill=LINE, width=1)
    yy += 16
    d.text((rx + 28, yy), "Where the 22 clips come from", font=font(18, "semibold"), fill=NAVY)
    yy += 36
    src_lab = {
        "rk140000": "Royal Gazette name list",
        "const2554": "Constitution amendment",
        "botmpr2567": "BOT monetary-policy report",
    }
    for k, v in stats["by_source"].items():
        d.text((rx + 28, yy), src_lab.get(k, k), font=font(17, "regular"), fill=INK)
        d.text((rx + 28 + 300, yy), f"{v['clipped']} / {v['n']}", font=font(17, "semibold"), fill=ACCENT if v["clipped"] else GREEN)
        yy += 32
    yy += 10
    d.text((rx + 28, yy), "21 of 22 flags are on the name list.", font=font(17, "medium"), fill=INK)
    yy += 28
    d.text((rx + 28, yy), "Opening the crops shows that most of the", font=font(16, "regular"), fill=MUTED)
    yy += 24
    d.text((rx + 28, yy), "ink outside the CRAFT box is a line number", font=font(16, "regular"), fill=MUTED)
    yy += 24
    d.text((rx + 28, yy), "(e.g. ๑๑), not a Thai tone mark. These pages", font=font(16, "regular"), fill=MUTED)
    yy += 24
    d.text((rx + 28, yy), "are digital PDFs, not scans or photographs.", font=font(16, "regular"), fill=MUTED)

    y = max(cy + clip.height + 50, ry + 540) + 8
    y = footer(d, y, extra="no CER — ground truth not yet verified")
    return save(im, "craft_fail_example.png", y=y)


def fig_pipeline():
    im, d = new_canvas(900)
    y = title_block(
        d, "CPU-only pipeline",
        "Every stage runs on CPU. Adaptive refinement is a box post-process: it does not retrain CRAFT or Tesseract. "
        "The spell-correction stage is measured, then dropped.",
    )
    stages = [
        ("Document\nline image", NAVY),
        ("Detector\nCRAFT or projection", PROJ_C),
        ("Box refinement\nadaptive alpha·h", ACCENT),
        ("Tesseract OCR\ntha  ·  PSM 7", NAVY),
        ("Normalize only\ncompose sara am", GREEN),
        ("CER / WER\nvs ground truth", NAVY),
    ]
    n = len(stages)
    box_w, box_h = 200, 130
    gap = 30
    total = n * box_w + (n - 1) * gap
    x0 = (W - total) // 2
    yy = y + 40
    fn = font(18, "semibold")
    for i, (lab, col) in enumerate(stages):
        x = x0 + i * (box_w + gap)
        rounded(d, (x, yy, x + box_w, yy + box_h), 14, fill=col)
        # multiline center
        lines = lab.split("\n")
        th = len(lines) * 26
        ty = yy + (box_h - th) // 2
        for line in lines:
            tw = text_w(d, line, fn)
            d.text((x + (box_w - tw) // 2, ty), line, font=fn, fill=(255, 255, 255))
            ty += 26
        if i < n - 1:
            ax0 = x + box_w + 4
            ax1 = x + box_w + gap - 4
            mid = yy + box_h // 2
            d.line((ax0, mid, ax1, mid), fill=NAVY, width=3)
            d.polygon([(ax1, mid), (ax1 - 10, mid - 7), (ax1 - 10, mid + 7)], fill=NAVY)
    # dropped stage callout
    y2 = yy + box_h + 40
    rounded(d, (MARGIN, y2, W - MARGIN, y2 + 90), 12, fill=LIGHT)
    d.text((MARGIN + 24, y2 + 18), "Measured, then dropped:  normalize + PyThaiNLP spell.correct on out-of-dictionary Thai tokens of length ≥ 5.",
           font=font(18, "medium"), fill=INK)
    d.text((MARGIN + 24, y2 + 50), "It changes only a few lines and breaks proper nouns (ไอแอพพ์ → ไออพพะ).  Correction cost is < 0.1 ms / line median.",
           font=font(18, "regular"), fill=MUTED)
    y = y2 + 110
    y = footer(d, y)
    return save(im, "pipeline.png", y=y)


def write_results_md(rows, summary):
    by = summary["by"]
    T = summary["timing_by_condition"]
    tests = summary["tests"]
    repro = summary["reproduction"]
    mem = summary["memory_MB"]
    fail = summary["craft_fail_set"]["overall"]
    fail_src = summary["craft_fail_set"]["by_source"]
    grid = summary["protocol"]["correction"]["tune_grid"]
    chosen = summary["protocol"]["correction"]["chosen"]

    def bws(c):
        v = by[c]["vs_craft"]
        return f"{v['better']}/{v['worse']}/{v['same']}"

    def test_block(t):
        w = t["wilcoxon"]
        b = t["bootstrap_mean_delta"]
        bws_d = t["better_worse_same"]
        p = w.get("p_wilcox")
        p_s = "1.00" if p == 1 else (f"{p:.3f}" if p >= 0.001 else f"{p:.3e}")
        return (
            f"- **{t['method_a']} vs {t['method_b']}**, {t['cond']}, n=30 "
            f"(non-zero pairs {w['n_nonzero']}): mean ΔCER = {t['mean_delta']:+.4f} "
            f"(ours − CRAFT). better/worse/same = {bws_d['better']}/{bws_d['worse']}/{bws_d['same']}. "
            f"Wilcoxon signed-rank two-sided, zeros dropped (zero_method=wilcox): p = {p_s} "
            f"(Pratt p = {w.get('p_pratt'):.3f}). "
            f"Bootstrap 95% CI of mean ΔCER (10,000 resamples, seed 20261112): "
            f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]."
        )

    # reproduction table lines
    repro_lines = []
    for k, v in repro.items():
        mark = "MATCH" if v.get("match") else "MISMATCH"
        if "better_worse_same" in k:
            repro_lines.append(f"- `{k}`: expected {v['expected']}, got {v['got']} — **{mark}**")
        else:
            diff = v.get("abs_diff")
            repro_lines.append(
                f"- `{k}`: expected {v['expected']}, got {v['got']} (abs diff {diff}) — **{mark}**"
            )

    md = f"""# Thai OCR adaptive-α rerun — 12 Nov 2026 (Asia/Bangkok)

Fresh held-out evaluation written only to `out/rerun-20261112/`. Existing `out/` folders were not modified. No web-app Batch run, no `POST /api/heldout`, no retuning, no git commit.

## Protocol

- Dataset: Hugging Face `thai-ocr-evaluation`, 58 lines with non-empty ground truth.
- Split: `sha256(f"{{seed}}:{{line_id}}") % 10000 < 5000 → tune`, seed 42. Tune n=28, held-out n=30.
- Conditions: **clean** (original images as single-line pages) and **tight** (3 lines of the same category stacked with a 2 px gap), both from `scripts/craft_stress.build_conditions`.
- Detectors: CRAFT via EasyOCR 1.7.2 (`craft_mlt_25k`, CPU, `recognizer=False`), grayscale converted to BGR, `text_threshold=0.7`, `low_text=0.4`, `link_threshold=0.4`, `width_ths=1.0`. Projection: horizontal ink projection, `frac=0.05`, runs shorter than 30% of median height dropped (`det_proj`).
- Refinement (not retuned; same settings as `craft_stress.py`): adaptive `α=0.3`; projection symmetric `r=0.2`; projection asymmetric `rt=0.2, rb=0.05`. Clean pages have no neighbours. Tight pages use the other lines on the stacked page as neighbours, with a midline cap.
- OCR: existing `tbr.ocr.ocr()` wrapper — Tesseract 5.5.3, **`lang=tha`** (not `tha+eng`), `--psm 7 --oem 1`, white `crop_border=10`. This is the same wrapper that produced the earlier held-out numbers.
- CER: macro-average of per-line NFC, whitespace-stripped character error rate (`tbr.eval.cer`).
- WER: macro-average of per-line PyThaiNLP 5.4.0 `newmm` word error rate (`scripts/word_assembly.wer`).
- Correction grid re-run on the 28 tune lines only (clean, averaging CRAFT and Projection+adaptive), then applied to held-out.

## Reproduction

All previously reported CER / WER / 2-3-25 counts **reproduced exactly**.

{chr(10).join(repro_lines)}

Presented shorthand in earlier discussion (0.742, 0.667, 0.867, 0.591, 0.613) is just rounding of the 4-decimal values above.

Latency and RAM are **not** exact matches — they depend on machine load and what is already resident:

- This rerun, **clean** held-out median: CRAFT detect **{T['clean']['craft_det_ms']['median']:.2f} ms/line**, projection **{T['clean']['proj_det_ms']['median']:.2f} ms/line**, adaptive refine on projection **{T['clean']['refine_proj_adaptive_ms']['median']:.2f} ms/line**.
- Previous word-assembly clean medians: CRAFT 40.29, projection 0.22, refine 0.20 ms/line.
- Tight medians are lower for detection because page time is divided by 3 lines: CRAFT {T['tight']['craft_det_ms']['median']:.2f} ms/line, projection {T['tight']['proj_det_ms']['median']:.2f}.
- Peak RSS this run: **{mem['peak_MB']:.1f} MB (~{mem['peak_MB']/1024:.2f} GB)**. After CRAFT warmup already {mem['after_warmup_MB']:.1f} MB. Previous word-assembly peak: 1611.5 MB. Same order of magnitude (~1.6–1.7 GB), almost all torch/CRAFT.

## Held-out results (n=30)

| Method | Clean CER | Clean WER | Tight CER | Tight WER | vs CRAFT clean | vs CRAFT tight |
|---|---:|---:|---:|---:|---|---|
| CRAFT | {by['clean|craft']['cer']:.4f} | {by['clean|craft']['wer']:.4f} | {by['tight|craft']['cer']:.4f} | {by['tight|craft']['wer']:.4f} | — | — |
| CRAFT + adaptive | {by['clean|craft_adaptive']['cer']:.4f} | {by['clean|craft_adaptive']['wer']:.4f} | {by['tight|craft_adaptive']['cer']:.4f} | {by['tight|craft_adaptive']['wer']:.4f} | {bws('clean|craft_adaptive')} | {bws('tight|craft_adaptive')} |
| Projection | {by['clean|proj']['cer']:.4f} | {by['clean|proj']['wer']:.4f} | {by['tight|proj']['cer']:.4f} | {by['tight|proj']['wer']:.4f} | {bws('clean|proj')} | {bws('tight|proj')} |
| **Projection + adaptive** | **{by['clean|proj_adaptive']['cer']:.4f}** | **{by['clean|proj_adaptive']['wer']:.4f}** | **{by['tight|proj_adaptive']['cer']:.4f}** | **{by['tight|proj_adaptive']['wer']:.4f}** | {bws('clean|proj_adaptive')} | {bws('tight|proj_adaptive')} |
| Projection + symmetric (r=0.2) | {by['clean|proj_symmetric']['cer']:.4f} | {by['clean|proj_symmetric']['wer']:.4f} | {by['tight|proj_symmetric']['cer']:.4f} | {by['tight|proj_symmetric']['wer']:.4f} | {bws('clean|proj_symmetric')} | {bws('tight|proj_symmetric')} |
| Projection + asymmetric (rt=0.2, rb=0.05) | {by['clean|proj_asymmetric']['cer']:.4f} | {by['clean|proj_asymmetric']['wer']:.4f} | {by['tight|proj_asymmetric']['cer']:.4f} | {by['tight|proj_asymmetric']['wer']:.4f} | {bws('clean|proj_asymmetric')} | {bws('tight|proj_asymmetric')} |

On clean images Projection + adaptive is the lowest CER (0.2351), barely ahead of Projection + symmetric (0.2363) and CRAFT (0.2375). On tight spacing it is clearly the lowest CER (0.2847) and WER (0.5907); CRAFT + adaptive collapses (0.6132).

### Post-OCR on Projection + adaptive

Tune grid (clean, 28 lines, mean ΔCER of CRAFT and Proj+adaptive) chose the same setting as before: **spell, minlen=5**, tune ΔCER = {chosen['tune_delta_cer']}. Grid: {grid}.

| Variant | Clean CER | Clean WER | Tight CER | Tight WER | Lines changed (clean / tight) |
|---|---:|---:|---:|---:|---|
| Raw | {by['clean|proj_adaptive']['cer']:.4f} | {by['clean|proj_adaptive']['wer']:.4f} | {by['tight|proj_adaptive']['cer']:.4f} | {by['tight|proj_adaptive']['wer']:.4f} | — |
| Normalize only | {by['clean|proj_adaptive']['cer_norm']:.4f} | {by['clean|proj_adaptive']['wer_norm']:.4f} | {by['tight|proj_adaptive']['cer_norm']:.4f} | {by['tight|proj_adaptive']['wer_norm']:.4f} | {by['clean|proj_adaptive']['changed_norm']} / {by['tight|proj_adaptive']['changed_norm']} |
| Normalize + spell (minlen=5) | {by['clean|proj_adaptive']['cer_corr']:.4f} | {by['clean|proj_adaptive']['wer_corr']:.4f} | {by['tight|proj_adaptive']['cer_corr']:.4f} | {by['tight|proj_adaptive']['wer_corr']:.4f} | {by['clean|proj_adaptive']['changed_corr']} / {by['tight|proj_adaptive']['changed_corr']} |

Normalize-only helps and never hurts in this set (ํา → ำ, e.g. `pdf_enth_9` ตํากว่า → ตำกว่า, clean CER 0.4615 → 0.3846). Spell correction also “fixes” that line but breaks the already-correct proper noun `real_5`: ไอแอพพ์เทคโนโลยี → ไออพพะเทคโนโลยี (CER 0 → 0.125). Same break appears under every detector. Keep normalize only.

## Statistical tests

Paired tests on per-line CER. Δ = method A − CRAFT; negative means A is better. Wilcoxon signed-rank, two-sided. The default (`zero_method=wilcox`) drops ties; Pratt keeps them. With only 5–9 non-tied lines on clean, power is low.

{chr(10).join(test_block(t) for t in tests)}

Reading: on clean images, Projection + adaptive is a tiny improvement (mean Δ = −0.0024) and is **not significant** (p = 1.00; CI crosses 0). On tight spacing the mean gain is larger (−0.0407) but the 95% CI still crosses 0 (p = 0.57). CRAFT + adaptive is slightly worse on clean (not significant) and **significantly worse** on tight spacing (p = 0.001, CI [0.148, 0.439]).

## Latency and memory (this rerun)

Clean held-out medians: CRAFT {T['clean']['craft_det_ms']['median']:.2f} ms/line (mean {T['clean']['craft_det_ms']['mean']:.2f}, max {T['clean']['craft_det_ms']['max']:.2f}); projection {T['clean']['proj_det_ms']['median']:.2f} ms; adaptive refine {T['clean']['refine_proj_adaptive_ms']['median']:.2f} ms; Tesseract OCR on the proj+adaptive crop {T['clean']['ocr_proj_adaptive_ms']['median']:.1f} ms; normalize {T['clean']['norm_proj_adaptive_ms']['median']:.3f} ms; spell-correct median {T['clean']['corr_proj_adaptive_ms']['median']:.3f} ms (mean is higher because a few dictionary lookups are slow).

Peak RSS {mem['peak_MB']:.1f} MB. After importing / warming CRAFT already {mem['after_warmup_MB']:.1f} MB.

## CRAFT crop-failure candidate set

Copied from `out/craft-fail-20261112/stats.json` (not re-scored). 190 lines, 22 flagged as clipped (11.6%), **0 merged**, 0 undetected. By source: constitution amendment 1/84, Royal Gazette name list 21/58, BOT report 0/48. Visual review of the flagged crops shows that most “clips” are **left-side line numbers** (e.g. ๑๑), not upper/lower Thai marks. All source pages are digital PDFs, not scans or photographs. Ground truth is not yet verified, so **no CER is reported** on this set.

## Example lines (clean)

- `pdf_enth_5` GT ความเสี่ยงของ NCDs. CRAFT hyp ความเสียงของ ง0๐005 (CER 0.4118). CRAFT+adaptive ความเสียงของ (105 (CER 0.2941) — the gain is from covering the tall marks. Projection+adaptive ความเสียงของ |ง( 105 (CER 0.4118) — the box expands but Tesseract still misreads the Latin token.
- `real_5` GT ไอแอพพ์เทคโนโลยี. All four raw detectors: exact match, CER 0. Spell-correct: ไออพพะเทคโนโลยี, CER 0.125.

## Caveats

- n=30 is small. Non-significant “wins” on clean data should not be oversold; the honest claim is that Projection + adaptive **matches** CRAFT accuracy on clean lines at a much lower detect cost, and is the most stable method when lines are packed.
- Tight spacing is a synthetic 2 px stack of the same 58 lines, not naturally tight scanned pages.
- The crop-failure screen is also not a naturally hard scanned set, and has no verified GT yet.
- OCR language is `tha`, matching prior scripts, even though some write-ups said `tha+eng`.
- Adaptive α and projection pad ratios were **not retuned** on this rerun; they stay at the values previously chosen on the tune split.
- Latency/RAM vary across runs; CER/WER did not.
- Wilcoxon with many ties has low power on the clean comparisons.

## Assets

Figures are 1600 px wide, white background, Sarabun, navy `#1f3a68` + accent `#c45c26`, in `out/rerun-20261112/figures/`:

- `results_table_clean_tight.png`
- `bar_cer_clean_vs_tight.png`
- `latency_ram.png`
- `per_line_scatter.png`
- `method_alpha_h.png`
- `example_pdf_enth_5.png`
- `example_real_5.png`
- `craft_fail_example.png`
- `pipeline.png`

Also: `summary.json`, `per_line.json`, `results.csv`, this `RESULTS.md`. New scripts only: `scripts/rerun_20261112.py`, `scripts/render_rerun_20261112.py`.
"""
    path = OUT / "RESULTS.md"
    path.write_text(md, encoding="utf-8")
    print("wrote", path)
    return path


def main():
    rows, summary = load_data()
    timing = timing_by_condition(rows)
    summary["timing_by_condition"] = timing
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    FIG.mkdir(parents=True, exist_ok=True)
    fig_table(rows, summary)
    fig_bars(rows, summary)
    fig_latency_ram(rows, summary)
    fig_scatter(rows, summary)
    fig_method_alpha_h(rows, summary)
    fig_examples(rows)
    fig_craft_fail()
    fig_pipeline()
    write_results_md(rows, summary)
    print("done")


if __name__ == "__main__":
    main()
