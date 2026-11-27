"""CRAFT stress test (2026-11-11): how often do detector boxes clip Thai upper/lower marks on
harder input, and does adaptive help there?  Params are the EXISTING tuned ones (tune split,
clean data) from heldout_*_v2.json -- nothing is retuned on held-out.
Detectors: craft (easyocr CRAFT, CPU), proj (row-projection line segmentation), tess (Tesseract
psm-6 layout line boxes).  Conditions: clean, lowres, blur, skew, scan (fade+noise+jpeg),
tight (3-line pages, 2px gap), tight_scan.
Usage: .venv/bin/python scripts/craft_stress.py   -> out/craft-stress-20261111/"""
from __future__ import annotations
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, pytesseract

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tbr.config import CFG
from tbr.dataio.boxes import load_items, ink_boxes
from tbr.eval.cer import cer
from tbr.methods import METHODS
from tbr.methods.adaptive import binarize_ink
from tbr.ocr import ocr
from run_experiment import crop
from scripts.rerun_heldout_v2 import split_of

OUT = CFG.out_dir / "craft-stress-20261111"
RNG = np.random.default_rng(20261111)
# tuned on tune split (clean) -- heldout_{craft,tight}_all_tesseract_v2.json
P_CRAFT = dict(symmetric={"r": 0.0}, asymmetric={"rt": 0.15, "rb": 0.0}, adaptive={"alpha": 0.3})
P_TIGHT = dict(symmetric={"r": 0.2}, asymmetric={"rt": 0.2, "rb": 0.05}, adaptive={"alpha": 0.3})


# ---------- degradations (geometry-preserving except skew) ----------
def lowres(g): h, w = g.shape; s = cv2.resize(g, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA); return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
def blur(g): return cv2.GaussianBlur(g, (0, 0), 1.2)
def scan(g):
    f = 255 - 0.6 * (255 - g.astype(np.float32))            # faded ink
    f = f + RNG.normal(0, 12, g.shape)                         # sensor noise
    f = np.clip(f, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], cv2.IMREAD_GRAYSCALE)
def skew(g, deg=2.0):
    h, w = g.shape; pad = cv2.copyMakeBorder(g, h // 2, h // 2, 0, 0, cv2.BORDER_REPLICATE)
    M = cv2.getRotationMatrix2D((w / 2, pad.shape[0] / 2), deg, 1.0)
    return cv2.warpAffine(pad, M, (w, pad.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def build_conditions(items):
    """-> {cond: [page dict(gray, lines=[(item, full_box, tight_box)])]}"""
    gray = {str(it.image): cv2.imread(str(it.image), cv2.IMREAD_GRAYSCALE) for it in items}
    single = lambda f: [dict(gray=f(gray[str(it.image)]), lines=[(it, it.full_box, it.tight_box)]) for it in items]
    conds = {"clean": single(lambda g: g), "lowres": single(lowres), "blur": single(blur), "scan": single(scan)}
    sk = []
    for it in items:
        g = skew(gray[str(it.image)]); b = ink_boxes(g)       # GT boxes re-derived on rotated clean image
        sk.append(dict(gray=g, lines=[(it, b[1], b[0])]))
    conds["skew"] = sk
    # tight line spacing: stack 3 lines (same category) cut at their full_box rows, gap 2px
    pages, gap = [], 2
    bycat = {}
    for it in items: bycat.setdefault(it.category, []).append(it)
    for cat, its in bycat.items():
        for k in range(0, len(its), 3):
            grp = its[k:k + 3]; W = max(gray[str(i.image)].shape[1] for i in grp)
            strips, lines, y = [], [], 0
            for i in grp:
                g = gray[str(i.image)]; fx, fy, fw, fh = i.full_box; tx, ty, tw, th = i.tight_box
                s = np.full((fh, W), 255, np.uint8); s[:, :g.shape[1]] = g[fy:fy + fh]
                strips += [s, np.full((gap, W), 255, np.uint8)]
                lines.append((i, (fx, y, fw, fh), (tx, y + ty - fy, tw, th))); y += fh + gap
            pages.append(dict(gray=np.vstack(strips[:-1]), lines=lines))
    conds["tight"] = pages
    conds["tight_scan"] = [dict(gray=scan(p["gray"]), lines=p["lines"]) for p in pages]
    return conds


# ---------- detectors: return list of (x0,x1,y0,y1) ----------
_det = None
def det_craft(g):
    global _det
    if _det is None:
        import easyocr; _det = easyocr.Reader(["th", "en"], gpu=False, recognizer=False, verbose=False)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); H, W = g.shape
    hb = _det.detect(img, text_threshold=0.7, low_text=0.4, link_threshold=0.4, width_ths=1.0)[0][0]
    return [(max(0, b[0]), min(W, b[1]), max(0, b[2]), min(H, b[3])) for b in hb]

def det_proj(g, frac=0.05):
    """Classic horizontal projection: rows with ink > frac*max form lines; runs < 30% median height dropped."""
    ink = binarize_ink(g) > 0; rows = ink.sum(1); on = rows > frac * max(1, rows.max())
    runs, s = [], None
    for y, v in enumerate(list(on) + [False]):
        if v and s is None: s = y
        elif not v and s is not None: runs.append((s, y)); s = None
    if not runs: return []
    med = np.median([b - a for a, b in runs]); out = []
    for a, b in runs:
        if b - a < 0.3 * med: continue
        xs = np.nonzero(ink[a:b].any(0))[0]; out.append((int(xs.min()), int(xs.max()) + 1, a, b))
    return out

def det_tess(g):
    d = pytesseract.image_to_data(g, lang=CFG.lang, config="--psm 6 --oem 1", output_type=pytesseract.Output.DICT)
    return [(d["left"][i], d["left"][i] + d["width"][i], d["top"][i], d["top"][i] + d["height"][i])
            for i in range(len(d["level"])) if d["level"][i] == 4]

DETS = {"craft": det_craft, "proj": det_proj, "tess": det_tess}


def match(bs, full, H, W):
    fx, fy, fw, fh = full
    m = [b for b in bs if fy <= (b[2] + b[3]) / 2 <= fy + fh]
    if not m:
        ov = [(min(b[3], fy + fh) - max(b[2], fy), b) for b in bs]
        ov = [o for o in ov if o[0] > 0]
        m = [max(ov)[1]] if ov else []
    if not m: return None
    x0, x1 = min(b[0] for b in m), max(b[1] for b in m); y0, y1 = min(b[2] for b in m), max(b[3] for b in m)
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


def clip_info(box, full, g):
    """full_box clip (> t px above/below) and 'cut component' (an ink CC straddles box top/bottom edge)."""
    x, y, w, h = box; fx, fy, fw, fh = full; t = max(2, round(0.05 * fh))
    top, bot = fy < y - t, fy + fh > y + h + t
    ink = binarize_ink(g[:, max(0, x):x + w]); _, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    mn = max(4, int(0.002 * h * h)); cut_t = cut_b = False
    for cx, cy, cw, ch, a in st[1:]:
        if a < mn or ch > 1.5 * max(h, fh): continue
        cut_t |= cy < y - 1 and cy + ch > y + 1
        cut_b |= cy < y + h - 1 and cy + ch > y + h + 1
    return dict(clip_top=bool(top), clip_bot=bool(bot), clip=bool(top or bot), cut=bool(cut_t or cut_b))


def ocr_job(args):
    key, img, ref = args
    return key, cer(ocr(img), ref)


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "examples").mkdir(exist_ok=True)
    items = [it for it in load_items(CFG.datasets["thai-ocr-evaluation"]) if it.text.strip()]
    conds = build_conditions(items)
    rows, jobs, timing = [], [], {d: [] for d in DETS}
    timing["adaptive"] = []
    for cname, pages in conds.items():
        for pi, pg in enumerate(pages):
            g = pg["gray"]; H, W = g.shape
            for dname, fn in DETS.items():
                t0 = time.perf_counter(); bs = fn(g); dt = (time.perf_counter() - t0) * 1000
                timing[dname].append(dt / len(pg["lines"]))
                dboxes = {i.id: match(bs, full, H, W) for i, full, _ in pg["lines"]}
                for it, full, tight in pg["lines"]:
                    b0 = dboxes[it.id] or (0, 0, W, H)
                    nbs = [v for k, v in dboxes.items() if k != it.id and v]
                    P = P_CRAFT if dname == "craft" else P_TIGHT
                    boxes = {"none": METHODS["original"](b0, H)}
                    for m in ("symmetric", "asymmetric", "adaptive"):
                        t1 = time.perf_counter()
                        boxes[m] = METHODS[m](b0, H, gray=g, neighbors=nbs, **P[m])
                        if m == "adaptive": timing["adaptive"].append((time.perf_counter() - t1) * 1000)
                    boxes["full_box"] = tuple(full)
                    ci = clip_info(boxes["none"], full, g)
                    ca = clip_info(boxes["adaptive"], full, g)
                    base = dict(cond=cname, det=dname, line_id=it.id, category=it.category, split=split_of(it.id),
                                detected=dboxes[it.id] is not None, **ci, clip_after_adaptive=ca["clip"], cut_after_adaptive=ca["cut"])
                    for m, b in boxes.items():
                        if dname != "craft" and m == "full_box":  # oracle identical across detectors; OCR once
                            continue
                        r = dict(base, method=m, box=list(map(int, b)), cer=None); rows.append(r)
                        jobs.append((len(rows) - 1, crop(g, b), it.text))
                    if dname == "craft" and cname in ("clean", "tight", "scan", "tight_scan") and (ci["clip"] or ci["cut"]):
                        ex = OUT / "examples"; tag = f"{cname}_{it.id}"
                        cv2.imwrite(str(ex / f"{tag}_craft.png"), crop(g, boxes["none"]))
                        cv2.imwrite(str(ex / f"{tag}_adaptive.png"), crop(g, boxes["adaptive"]))
                        cv2.imwrite(str(ex / f"{tag}_fullbox.png"), crop(g, boxes["full_box"]))
        print(f"detected {cname}", flush=True)
    print(f"OCR jobs: {len(jobs)}", flush=True)
    with Pool(8) as pool:
        for k, c in pool.imap_unordered(ocr_job, jobs, chunksize=8):
            rows[k]["cer"] = round(c, 4)
    import csv
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(timing_ms_per_line={k: round(float(np.median(v)), 2) for k, v in timing.items()}),
              open(OUT / "timing.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
