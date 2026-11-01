"""Run real CRAFT (EasyOCR's CRAFT detector, CPU) on thai-ocr-evaluation images, match detections
to each GT line, write data/thai-ocr-evaluation/boxes_craft.json: {"items": {id: [x,y,w,h]}}.
Matching: keep CRAFT boxes whose vertical centre lies in the line's GT full_box y-range
(fallback: all boxes on the image), then take their union. Usage: .venv/bin/python scripts/craft_boxes.py"""
import json, sys
from pathlib import Path
import cv2, easyocr

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/thai-ocr-evaluation"
items = json.loads((D / "boxes.json").read_text())["items"]
det = easyocr.Reader(["th", "en"], gpu=False, recognizer=False, verbose=False)
out, miss = {}, 0
for it in items:
    img = cv2.imread(str(D / it["image"]))
    H, W = img.shape[:2]
    hb = det.detect(img, text_threshold=0.7, low_text=0.4, link_threshold=0.4, width_ths=1.0)[0][0]
    bs = [(max(0, b[0]), min(W, b[1]), max(0, b[2]), min(H, b[3])) for b in hb]
    fx, fy, fw, fh = it["full_box"]
    m = [b for b in bs if fy <= (b[2] + b[3]) / 2 <= fy + fh] or bs
    if not m:
        miss += 1; out[it["id"]] = None; continue
    x0, x1 = min(b[0] for b in m), max(b[1] for b in m); y0, y1 = min(b[2] for b in m), max(b[3] for b in m)
    out[it["id"]] = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
(D / "boxes_craft.json").write_text(json.dumps({"detector": "CRAFT (easyocr craft_mlt_25k)", "items": out}, indent=1))
print(f"{len(items)} lines, {len(items)-miss} matched, {miss} no detection -> {D/'boxes_craft.json'}")
