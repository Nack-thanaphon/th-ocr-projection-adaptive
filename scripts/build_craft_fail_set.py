"""Build a candidate CRAFT crop-failure Thai OCR set from public government PDFs.

The failure criterion is pre-registered in out/craft-fail-20261112/criterion.md
(written before detections in this run). This script does not edit existing
project files, does not touch out/heldout_* or the HF eval set, and does not
compute CER.

Usage: .venv/bin/python scripts/build_craft_fail_set.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytesseract

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_experiment import crop
from tbr.config import CFG
from tbr.methods import METHODS
from tbr.methods.adaptive import binarize_ink
from scripts.craft_stress import det_craft, det_proj, match

OUT = CFG.out_dir / "craft-fail-20261112"
PDF_DIR = OUT / "pdfs"
SEED = 20261112
ALPHA = 0.3  # existing CRAFT-tuned alpha; not retuned
CLIP_PX_MIN = 3
GAP_TIGHT = 2
BODY_ROW_FRAC = CFG.body_row_frac  # 0.35
OCR_LANG = "tha+eng"
OCR_CFG = f"--psm {CFG.psm} --oem {CFG.oem}"
BLUE = (227, 90, 52)    # BGR of #345ae3 CRAFT
GREEN = (35, 132, 35)   # BGR of #238443 projection+adaptive
DPI_ORDER = (150, 72, 100)  # fill order after native 150 (criterion 3.4)

# source_url is the official / commons page, not a transient CDN link
PAGES = [
    dict(
        key="const2554",
        pdf="wm_const_amend_2554.pdf",
        page=2,
        source_url="https://commons.wikimedia.org/wiki/File:%E0%B8%A3%E0%B8%B1%E0%B8%90%E0%B8%98%E0%B8%A3%E0%B8%A3%E0%B8%A1%E0%B8%99%E0%B8%B9%E0%B8%8D_%E0%B9%81%E0%B8%81%E0%B9%89%E0%B9%84%E0%B8%82%E0%B9%80%E0%B8%9E%E0%B8%B4%E0%B9%88%E0%B8%A1%E0%B9%80%E0%B8%95%E0%B8%B4%E0%B8%A1_%E0%B9%92%E0%B9%95%E0%B9%95%E0%B9%94_(%E0%B9%91).pdf",
        official="ราชกิจจานุเบกษา เล่ม ๑๒๘ ตอนที่ ๑๓ ก, ๔ มีนาคม ๒๕๕๔",
        column="auto",  # split if a gutter is found; use left only
    ),
    dict(
        key="rk140000",
        pdf="rk_140000.pdf",
        page=2,
        source_url="https://ratchakitcha.soc.go.th/documents/140000.pdf",
        official="ราชกิจจานุเบกษา เล่ม ๑๒๑ ตอนที่ ๔ ข, ๑๐ มีนาคม ๒๕๔๗",
        column="auto",
    ),
    dict(
        key="botmpr2567",
        pdf="bot_mpr_2567_q4.pdf",
        page=5,
        source_url="https://www.bot.or.th/content/dam/bot/documents/th/our-roles/monetary-policy/mpc-publication/monetary-policy-report/MPR_2567_Q4.pdf",
        official="รายงานนโยบายการเงิน ธนาคารแห่งประเทศไทย ไตรมาส 4 ปี 2567",
        column="auto",
    ),
]


def xywh(b):
    """(x0,x1,y0,y1) -> (x,y,w,h)."""
    x0, x1, y0, y1 = b
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def to_x0x1(box):
    x, y, w, h = box
    return x, x + w, y, y + h


def render_page(pdf_path: Path, page_1: int, dpi: int) -> np.ndarray:
    doc = pymupdf.open(pdf_path)
    page = doc[page_1 - 1]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    doc.close()
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    if arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return arr[:, :, 0].copy()


def _gutter_in_band(ink: np.ndarray, y0: int, y1: int) -> tuple[int, int] | None:
    """Return (width, center) of the widest low-ink valley in the central x-range, or None."""
    H, W = ink.shape
    col = ink[y0:y1].sum(0).astype(np.float32)
    if col.max() <= 0:
        return None
    thr = 0.05 * float(col.max())
    lo, hi = int(0.30 * W), int(0.70 * W)
    best = None
    s = None
    for x in range(lo, hi + 1):
        on = (col[x] < thr) if x < hi else False
        if on and s is None:
            s = x
        elif not on and s is not None:
            w = x - s
            if w >= 15:
                c = (s + x) // 2
                if best is None or w > best[0]:
                    best = (w, c)
            s = None
    return best


def find_gutter(gray: np.ndarray) -> int | None:
    """Return gutter center x if a 2-column valley is found, else None.

    A centered heading can hide a gutter in the mid-page band, so several
    vertical bands are tested; a gutter is accepted when at least two bands
    agree on the center within 15 px.
    """
    H, W = gray.shape
    ink = binarize_ink(gray) > 0
    bands = [(0.10, 0.45), (0.25, 0.75), (0.50, 0.90), (0.60, 0.95)]
    centers = []
    for a, b in bands:
        g = _gutter_in_band(ink, int(a * H), int(b * H))
        if g is not None:
            centers.append(g[1])
    if len(centers) < 2:
        return None
    # cluster centers that lie within 15 px
    centers.sort()
    best_group = []
    for c in centers:
        grp = [x for x in centers if abs(x - c) <= 15]
        if len(grp) > len(best_group):
            best_group = grp
    if len(best_group) < 2:
        return None
    return int(round(float(np.median(best_group))))


def left_column(gray: np.ndarray) -> tuple[np.ndarray, dict]:
    gutt = find_gutter(gray)
    if gutt is None:
        return gray, dict(split=False, gutter=None, x0=0, x1=gray.shape[1])
    crop_img = gray[:, :gutt].copy()
    return crop_img, dict(split=True, gutter=int(gutt), x0=0, x1=int(gutt))


def assemble_lines(proj_boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Turn raw det_proj (x0,x1,y0,y1) boxes into body-line (x,y,w,h) boxes."""
    if not proj_boxes:
        return []
    hs = [b[3] - b[2] for b in proj_boxes]
    median_h = float(np.median(hs))
    body_min = 0.7 * median_h
    attach = max(6, int(round(0.5 * median_h)))
    bodies, shorts = [], []
    for b in proj_boxes:
        (bodies if (b[3] - b[2]) >= body_min else shorts).append(b)
    # drop shorts that attach to a body; isolated shorts are dropped too
    out = []
    for b in bodies:
        out.append(xywh(b))
    out.sort(key=lambda t: t[1])
    return out


def filter_lines(lines, page_w: int) -> list[tuple[int, int, int, int]]:
    min_w = max(80, int(0.15 * page_w))
    return [b for b in lines if b[2] >= min_w]


def search_limits(box, img_h, neighbors):
    x, y, w, h = box
    lo, hi = max(0, y - h), min(img_h, y + h + h)
    for nx, ny, nw, nh in neighbors:
        if nx < x + w and x < nx + nw:
            if ny + nh <= y:
                lo = max(lo, (ny + nh + y) // 2)
            elif ny >= y + h:
                hi = min(hi, (y + h + ny) // 2)
    return lo, hi


def body_band_y(gray, box) -> tuple[int, int]:
    x, y, w, h = box
    strip = gray[y:y + h, x:x + w]
    if strip.size == 0:
        return y, y + h
    ink = binarize_ink(strip) > 0
    rows = ink.sum(1)
    if rows.max() == 0:
        return y, y + h
    dense = rows >= BODY_ROW_FRAC * rows.max()
    best, start, best_len = (0, h), None, 0
    for i in range(len(dense) + 1):
        if i < len(dense) and dense[i]:
            start = i if start is None else start
        elif start is not None:
            if i - start > best_len:
                best, best_len = (start, i), i - start
            start = None
    return y + best[0], y + best[1]


def clip_stats(gray, line_box, craft_box, neighbors) -> dict:
    """Return clip_px, clip_cc for mark CCs vs the CRAFT box."""
    H, W = gray.shape
    x, y, w, h = line_box
    lo, hi = search_limits(line_box, H, neighbors)
    if hi <= lo:
        return dict(clip_px=0, clip_cc=0, mark_cc=0)
    body_top, body_bot = body_band_y(gray, line_box)
    hm = max(2, round(0.02 * w))
    x0, x1 = max(0, x - hm), min(W, x + w + hm)
    mask = binarize_ink(gray[lo:hi, x0:x1])
    _, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(4, int(0.002 * h * h))
    cx, cy, cw, ch = craft_box
    clip_px = clip_cc = mark_cc = 0
    for sx, sy, sw, sh, area in st[1:]:
        if area < min_area or sh > 1.5 * h:
            continue
        ctop, cbot = lo + sy, lo + sy + sh
        cleft, cright = x0 + sx, x0 + sx + sw
        if cright <= x or cleft >= x + w:
            continue
        # mark region: component has some vertical extent above or below the body band
        if not (ctop < body_top or cbot > body_bot):
            continue
        # drop horizontal rules / underlines (common in gazette headers)
        if sw > 0.5 * w and sh < 0.3 * h:
            continue
        mark_cc += 1
        # count ink pixels of this CC that fall outside the CRAFT box
        cc = mask[sy:sy + sh, sx:sx + sw] > 0
        ys, xs = np.nonzero(cc)
        if len(ys) == 0:
            continue
        pgx, pgy = xs + cleft, ys + ctop
        outside = (pgx < cx) | (pgx >= cx + cw) | (pgy < cy) | (pgy >= cy + ch)
        nout = int(outside.sum())
        if nout:
            clip_px += nout
            clip_cc += 1
    return dict(clip_px=clip_px, clip_cc=clip_cc, mark_cc=mark_cc)


def merge_stats(gray, craft_box, median_h) -> dict:
    x, y, w, h = craft_box
    H, W = gray.shape
    x, y = max(0, x), max(0, y)
    w, h = min(W - x, w), min(H - y, h)
    if w <= 1 or h <= 1:
        return dict(n_peaks=0, merged=False)
    ink = binarize_ink(gray[y:y + h, x:x + w]) > 0
    rows = ink.sum(1)
    on = rows > 0.05 * max(1, int(rows.max()))
    runs, s = [], None
    for i, v in enumerate(list(on) + [False]):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i))
            s = None
    if not runs:
        return dict(n_peaks=0, merged=False)
    # Body-sized peaks only (same 0.7*median_h threshold as line assembly).
    # Short mark peaks sitting above/below the letter body are not a second text line.
    keep = [(a, b) for a, b in runs if (b - a) >= 0.7 * median_h]
    return dict(n_peaks=len(keep), merged=len(keep) >= 2)


def overlap_lines(craft_box, lines) -> int:
    cx, cy, cw, ch = craft_box
    n = 0
    for x, y, w, h in lines:
        ov = min(cy + ch, y + h) - max(cy, y)
        if ov >= 0.3 * h:
            n += 1
    return n


def make_tight(gray, lines, gap=GAP_TIGHT):
    """Restack body lines with 2px gaps; expand each strip to neighbour midpoints."""
    H, W = gray.shape
    if not lines:
        return gray, []
    strips, new_boxes = [], []
    y_out = 0
    for i, box in enumerate(lines):
        x, y, w, h = box
        lo, hi = search_limits(box, H, [b for j, b in enumerate(lines) if j != i])
        strips.append(gray[lo:hi, :])
        new_boxes.append((x, y_out + (y - lo), w, h))
        y_out += (hi - lo) + gap
        strips.append(np.full((gap, W), 255, np.uint8))
    if strips:
        strips = strips[:-1]
    return np.vstack(strips), new_boxes


def flag_type(clipped, merged, detected):
    if not detected:
        return "undetected"
    if clipped and merged:
        return "clipped+merged"
    if clipped:
        return "clipped"
    if merged:
        return "merged"
    return "ok"


def ocr_draft(img: np.ndarray) -> str:
    return pytesseract.image_to_string(img, lang=OCR_LANG, config=OCR_CFG).strip()


def draw_overlay(gray, craft_box, ada_box, line_box=None) -> np.ndarray:
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    def rect(box, color, th):
        if box is None:
            return
        x, y, w, h = [int(v) for v in box]
        cv2.rectangle(vis, (x, y), (x + max(w, 1) - 1, y + max(h, 1) - 1), color, th)
    if line_box is not None:
        rect(line_box, (180, 180, 180), 1)
    rect(craft_box, BLUE, 2)
    rect(ada_box, GREEN, 2)
    return vis


def line_window(gray, boxes, pad=18):
    """Crop a horizontal band covering the given boxes, for a compact overlay."""
    ys = []
    for b in boxes:
        if b is None:
            continue
        x, y, w, h = b
        ys += [y, y + h]
    if not ys:
        return gray
    H = gray.shape[0]
    y0, y1 = max(0, min(ys) - pad), min(H, max(ys) + pad)
    return gray[y0:y1], y0


def contact_sheet(items, out_path: Path, cols=3, thumb_w=720):
    if not items:
        return
    thumbs = []
    for it in items:
        img = it["img"]
        h, w = img.shape[:2]
        scale = thumb_w / max(w, 1)
        th = max(40, int(h * scale))
        img = cv2.resize(img, (thumb_w, th), interpolation=cv2.INTER_AREA)
        header = np.full((36, thumb_w, 3), 255, np.uint8)
        label = f"{it['id']}  {it['flag']}"
        cv2.putText(header, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (23, 43, 23), 1, cv2.LINE_AA)
        bar = np.zeros((4, thumb_w, 3), np.uint8)
        bar[:] = {"ok": (35, 132, 35), "clipped": (52, 90, 227), "merged": (80, 80, 200),
                  "clipped+merged": (52, 90, 227), "undetected": (80, 80, 80)}.get(it["flag"], (120, 120, 120))
        thumbs.append(np.vstack([header, bar, img]))
    # pad to multiple of cols
    while len(thumbs) % cols:
        thumbs.append(np.full_like(thumbs[0], 255))
    rows = []
    max_h = 0
    # equalize height per row
    for r in range(0, len(thumbs), cols):
        chunk = thumbs[r:r + cols]
        mh = max(t.shape[0] for t in chunk)
        padded = []
        for t in chunk:
            if t.shape[0] < mh:
                t = np.vstack([t, np.full((mh - t.shape[0], t.shape[1], 3), 255, np.uint8)])
            padded.append(t)
        rows.append(np.hstack(padded))
    # equalize width (already same) and stack; cap very tall sheets by writing as-is
    sheet = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def pick_review(rows):
    rng = np.random.default_rng(SEED)
    flagged = [r for r in rows if r["flag_type"] not in ("ok",)]
    unflagged = [r for r in rows if r["flag_type"] == "ok"]
    used = set()
    review = list(flagged)
    for f in flagged:
        cands = [u for u in unflagged if u["page_key"] == f["page_key"] and u["id"] not in used]
        if not cands:
            continue
        cands.sort(key=lambda u: (abs(u["line_h"] - f["line_h"]), u["id"]))
        used.add(cands[0]["id"])
        review.append(cands[0])
    # up to 10 random unflagged from pages with zero flags
    pages_with_flags = {f["page_key"] for f in flagged}
    pool = [u for u in unflagged if u["page_key"] not in pages_with_flags and u["id"] not in used]
    if pool:
        k = min(10, len(pool))
        idx = rng.choice(len(pool), size=k, replace=False)
        review.extend(pool[i] for i in idx)
    # unique, stable order: flagged first, then unflagged
    seen, out = set(), []
    for r in review:
        if r["id"] not in seen:
            seen.add(r["id"]); out.append(r)
    return out


def apply_cap(candidates):
    """candidates: list of dicts with variant in {150, tight150, 72, 100} and page key order."""
    by = defaultdict(list)
    for r in candidates:
        by[r["variant"]].extend([r] if False else [])
    # group by (variant, page_key) preserving PAGES order
    order_keys = [p["key"] for p in PAGES]

    def pages_of(variant):
        groups = defaultdict(list)
        for r in candidates:
            if r["variant"] == variant:
                groups[r["page_key"]].append(r)
        return groups

    selected = []
    # 1) all native 150
    g = pages_of("150")
    for k in order_keys:
        selected.extend(g.get(k, []))
    # 2) tight150 whole pages while <= 200 (always try to add)
    g = pages_of("tight150")
    if len(selected) <= 200:
        for k in order_keys:
            chunk = g.get(k, [])
            if not chunk:
                continue
            if len(selected) + len(chunk) <= 200 or not selected:
                # if adding exceeds 200 but we have no tight yet and want some tight:
                # criterion: add whole pages until near 200. If first tight page would
                # exceed, still add it only if selected is the 150 set and we stay
                # "near" 200 — do not split a page. If it would go far over, stop.
                if len(selected) + len(chunk) <= 200:
                    selected.extend(chunk)
                elif len(selected) < 200 and (len(selected) + len(chunk) - 200) <= 20:
                    # "จนใกล้ 200" — allow a small overflow to keep a whole page
                    selected.extend(chunk)
                    break
                else:
                    break
    # 3) 72 then 100, whole pages, no overflow beyond 200
    for variant in ("72", "100"):
        g = pages_of(variant)
        for k in order_keys:
            chunk = g.get(k, [])
            if len(selected) + len(chunk) <= 200:
                selected.extend(chunk)
    return selected


def main():
    pytesseract.pytesseract.tesseract_cmd = CFG.tesseract_cmd
    for sub in ("pages", "tight", "crops", "overlays", "review"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # ---- render + segment (no CRAFT yet) ----
    page_imgs = {}  # (key, variant) -> dict(gray, lines, meta)
    manifest = dict(criterion="criterion.md", seed=SEED, pages=[], unused_note="see sources.json")
    for spec in PAGES:
        pdf = PDF_DIR / spec["pdf"]
        if not pdf.exists():
            raise SystemExit(f"missing PDF {pdf}")
        col_info_150 = None
        for dpi in (150, 100, 72):
            g_full = render_page(pdf, spec["page"], dpi)
            g, col = left_column(g_full)
            if dpi == 150:
                col_info_150 = col
            # use same rule at each dpi independently (gutter scales with raster)
            lines = filter_lines(assemble_lines(det_proj(g)), g.shape[1])
            tag = f"{spec['key']}_p{spec['page']}_dpi{dpi}"
            page_path = OUT / "pages" / f"{tag}.png"
            cv2.imwrite(str(page_path), g)
            page_imgs[(spec["key"], str(dpi))] = dict(
                gray=g, lines=lines, dpi=dpi, variant=str(dpi),
                path=page_path, col=col, spec=spec, tag=tag,
            )
            print(f"render {tag} {g.shape[1]}x{g.shape[0]} split={col['split']} lines={len(lines)}", flush=True)
        # tight from 150, inheriting assembled line units
        rec150 = page_imgs[(spec["key"], "150")]
        g_t, lines_t = make_tight(rec150["gray"], rec150["lines"])
        tag_t = f"{spec['key']}_p{spec['page']}_tight150"
        path_t = OUT / "tight" / f"{tag_t}.png"
        cv2.imwrite(str(path_t), g_t)
        page_imgs[(spec["key"], "tight150")] = dict(
            gray=g_t, lines=lines_t, dpi=150, variant="tight150",
            path=path_t, col=rec150["col"], spec=spec, tag=tag_t,
        )
        print(f"tight  {tag_t} {g_t.shape[1]}x{g_t.shape[0]} lines={len(lines_t)}", flush=True)
        manifest["pages"].append(dict(
            key=spec["key"], pdf=spec["pdf"], page=spec["page"],
            source_url=spec["source_url"], official=spec["official"],
            column=col_info_150, n_lines_150=len(rec150["lines"]),
        ))

    # ---- cap selection (line inventory only, no CRAFT) ----
    inventory = []
    for (key, variant), rec in page_imgs.items():
        for i, box in enumerate(rec["lines"], 1):
            inventory.append(dict(
                page_key=f"{key}_{rec['variant']}",
                key=key, variant=variant, idx=i, box=box,
                line_h=box[3],
            ))
    # re-attach to cap by reconstructing candidate stubs
    stubs = [dict(variant=it["variant"], page_key=it["key"], **{k: it[k] for k in ("idx",)}) for it in inventory]
    # apply_cap expects full rows with variant/page_key; use unique line keys
    cap_input = [dict(variant=it["variant"], page_key=it["key"], uid=f"{it['key']}:{it['variant']}:{it['idx']}") for it in inventory]
    selected_stubs = apply_cap(cap_input)
    selected_ids = {(s["page_key"], s["variant"], int(s["uid"].split(":")[-1]) if "uid" in s else s.get("idx")) for s in selected_stubs}
    # apply_cap preserves dicts, so uid is there
    selected_ids = {s["uid"] for s in selected_stubs}
    print(f"inventory {len(inventory)} lines, after cap {len(selected_ids)}", flush=True)
    by_var = defaultdict(int)
    for s in selected_stubs:
        by_var[s["variant"]] += 1
    print("cap by variant", dict(by_var), flush=True)

    # ---- CRAFT + flags (only on selected pages; run CRAFT per page image) ----
    # If a variant of a page has any selected line, run CRAFT on the whole page (all its lines are selected together by design).
    sel_pages = {(s["page_key"], s["variant"]) for s in selected_stubs}
    rows = []
    for (key, variant), rec in page_imgs.items():
        if (key, variant) not in sel_pages:
            continue
        g, lines = rec["gray"], rec["lines"]
        H, W = g.shape
        # det_craft expects a grayscale page and converts to BGR itself
        craft_raw = det_craft(g)
        median_h = float(np.median([b[3] for b in lines])) if lines else 1.0
        matched = [match(craft_raw, box, H, W) for box in lines]
        print(f"CRAFT {rec['tag']} boxes={len(craft_raw)} lines={len(lines)}", flush=True)
        for i, (box, cbox) in enumerate(zip(lines, matched), 1):
            nbs = [b for j, b in enumerate(lines) if j != i - 1]
            detected = cbox is not None
            if not detected:
                cbox = None
                ada = None
                cs = dict(clip_px=0, clip_cc=0, mark_cc=0)
                ms = dict(n_peaks=0, merged=False)
                ov = 0
                clipped = merged = False
            else:
                ada = METHODS["adaptive"](cbox, H, gray=g, neighbors=nbs, alpha=ALPHA)
                cs = clip_stats(g, box, cbox, nbs)
                ms = merge_stats(g, cbox, median_h)
                ov = overlap_lines(cbox, lines)
                clipped = cs["clip_px"] >= CLIP_PX_MIN
                merged = bool(ms["merged"])
            ft = flag_type(clipped, merged, detected)
            lid = f"{rec['tag']}_{i:02d}"
            dpi_label = "tight150" if variant == "tight150" else int(variant) if variant.isdigit() else variant
            rows.append(dict(
                id=lid, key=key, page_key=f"{key}_{variant}", variant=variant,
                source_url=rec["spec"]["source_url"], page=rec["spec"]["page"],
                dpi=dpi_label, flag_type=ft, detected=detected,
                clip_px=cs["clip_px"], clip_cc=cs["clip_cc"], mark_cc=cs["mark_cc"],
                n_peaks=ms["n_peaks"], merged_by_overlap=ov >= 2,
                line_box=list(map(int, box)), craft_box=None if cbox is None else list(map(int, cbox)),
                adaptive_box=None if ada is None else list(map(int, ada)),
                line_h=int(box[3]), page_tag=rec["tag"], page_path=str(rec["path"].relative_to(OUT)),
                gray_key=(key, variant), idx=i,
            ))

    # ---- review set: crops, overlays, tesseract drafts (no CER) ----
    review = pick_review(rows)
    review_ids = {r["id"] for r in review}
    print(f"rows {len(rows)} flagged {sum(r['flag_type']!='ok' for r in rows)} review {len(review)}", flush=True)

    sheet_items = []
    for r in review:
        rec = page_imgs[r["gray_key"]]
        g = rec["gray"]
        cbox, abox, lbox = r["craft_box"], r["adaptive_box"], r["line_box"]
        # crops
        craft_crop = crop(g, tuple(cbox)) if cbox else np.full((20, 40), 255, np.uint8)
        ada_crop = crop(g, tuple(abox)) if abox else craft_crop
        crop_path = OUT / "crops" / f"{r['id']}_craft.png"
        ada_path = OUT / "crops" / f"{r['id']}_adaptive.png"
        cv2.imwrite(str(crop_path), craft_crop)
        cv2.imwrite(str(ada_path), ada_crop)
        # overlay: line window + boxes
        band, y0 = line_window(g, [cbox, abox, lbox])
        shift = lambda b: None if b is None else (b[0], b[1] - y0, b[2], b[3])
        ov = draw_overlay(band, shift(cbox), shift(abox), shift(lbox))
        overlay_path = OUT / "overlays" / f"{r['id']}.png"
        cv2.imwrite(str(overlay_path), ov)
        draft = ocr_draft(craft_crop) if cbox else ""
        r["image_path"] = str(crop_path.relative_to(OUT))
        r["overlay_path"] = str(overlay_path.relative_to(OUT))
        r["adaptive_crop_path"] = str(ada_path.relative_to(OUT))
        r["tesseract_draft"] = draft
        sheet_items.append(dict(id=r["id"], flag=r["flag_type"], img=ov))

    contact_sheet(sheet_items, OUT / "contact_sheet.png", cols=2, thumb_w=800)
    # also a flagged-only sheet if mixed
    contact_sheet([s for s in sheet_items if s["flag"] != "ok"], OUT / "contact_sheet_flagged.png", cols=2, thumb_w=800)

    # ---- gt_todo.csv (review rows only, as the human checklist) ----
    # plus a full flags.csv for stats
    todo_fields = ["id", "source_url", "page", "dpi", "flag_type", "image_path", "overlay_path", "tesseract_draft", "ground_truth"]
    with open(OUT / "gt_todo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=todo_fields)
        w.writeheader()
        for r in review:
            w.writerow({k: ("" if k == "ground_truth" else r.get(k, "")) for k in todo_fields})

    flag_fields = ["id", "key", "variant", "dpi", "page", "source_url", "flag_type", "detected",
                   "clip_px", "clip_cc", "mark_cc", "n_peaks", "merged_by_overlap",
                   "line_box", "craft_box", "adaptive_box", "page_path"]
    with open(OUT / "flags.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=flag_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in flag_fields})

    def stats_of(sel):
        n = len(sel)
        def c(pred): return sum(1 for r in sel if pred(r))
        return dict(
            n=n,
            clipped=c(lambda r: "clipped" in r["flag_type"]),
            merged=c(lambda r: r["flag_type"] in ("merged", "clipped+merged")),
            clipped_and_merged=c(lambda r: r["flag_type"] == "clipped+merged"),
            undetected=c(lambda r: r["flag_type"] == "undetected"),
            ok=c(lambda r: r["flag_type"] == "ok"),
            any_failure=c(lambda r: r["flag_type"] not in ("ok",)),
            rate=round(c(lambda r: r["flag_type"] not in ("ok",)) / n, 4) if n else None,
            clipped_rate=round(c(lambda r: "clipped" in r["flag_type"]) / n, 4) if n else None,
            merged_rate=round(c(lambda r: r["flag_type"] in ("merged", "clipped+merged")) / n, 4) if n else None,
        )

    by_dpi, by_src = {}, {}
    for r in rows:
        by_dpi.setdefault(str(r["dpi"]), []).append(r)
        by_src.setdefault(r["key"], []).append(r)
    summary = dict(
        n_pages=len(sel_pages),
        n_images=len({r["page_tag"] for r in rows}),
        overall=stats_of(rows),
        by_dpi={k: stats_of(v) for k, v in by_dpi.items()},
        by_source={k: stats_of(v) for k, v in by_src.items()},
        review_n=len(review),
        review_flagged=sum(r["flag_type"] != "ok" for r in review),
        review_unflagged=sum(r["flag_type"] == "ok" for r in review),
        paths=dict(
            criterion=str((OUT / "criterion.md").relative_to(OUT)),
            gt_todo="gt_todo.csv",
            flags="flags.csv",
            contact_sheet="contact_sheet.png",
            contact_sheet_flagged="contact_sheet_flagged.png",
        ),
        ocr=dict(lang=OCR_LANG, config=OCR_CFG, crop_border=CFG.crop_border),
        craft=dict(text_threshold=0.7, low_text=0.4, link_threshold=0.4, width_ths=1.0, gpu=False),
        adaptive=dict(alpha=ALPHA),
        cap=dict(inventory=len(inventory), selected=len(rows), by_variant=dict(by_var)),
        manifest_pages=manifest["pages"],
        note="No CER/WER is reported. tesseract_draft is a starting point for human ground truth only.",
    )
    (OUT / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2), flush=True)
    print("by_dpi", json.dumps(summary["by_dpi"], ensure_ascii=False, indent=2), flush=True)
    print("by_source", json.dumps(summary["by_source"], ensure_ascii=False, indent=2), flush=True)
    print(f"done -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
