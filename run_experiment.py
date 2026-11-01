"""Run 4 box-refinement methods (+ GT oracle) -> Tesseract -> CER.
Usage: python run_experiment.py [--data thai-ocr-evaluation] [--no-crops]"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import cv2

from tbr.config import CFG, Box
from tbr.dataio.boxes import Item, load_items
from tbr.eval.cer import cer
from tbr.eval.summarize import print_table
from tbr.methods import METHODS, param_grid
from tbr.ocr import ocr

ORDER = [*METHODS, "oracle_full_box"]


def fmt(params: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in params.items()) or "-"


def crop(gray, box: Box):
    x, y, w, h = box
    b = CFG.crop_border
    return cv2.copyMakeBorder(gray[y:y + h, x:x + w], b, b, b, b, cv2.BORDER_CONSTANT, value=255)


def run(items: list[Item], out: Path, save_crops: bool) -> list[dict]:
    by_image: dict[Path, list[Item]] = defaultdict(list)
    for it in items:
        by_image[it.image].append(it)
    rows = []
    for image, group in by_image.items():
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        for it in group:
            neighbors = [o.tight_box for o in group if o is not it]
            jobs = [(m, p) for m in METHODS for p in param_grid(m)] + [("oracle_full_box", {})]
            for method, params in jobs:
                t0 = time.perf_counter()
                box = (it.full_box if method == "oracle_full_box" else
                       METHODS[method](it.tight_box, gray.shape[0], gray=gray,
                                       neighbors=neighbors, **params))
                img = crop(gray, box)
                hyp = ocr(img)
                ms = (time.perf_counter() - t0) * 1000
                if save_crops:
                    d = out / "crops" / method; d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{fmt(params).replace('=', '').replace(',', '_')}_{it.id}.png"), img)
                rows.append(dict(method=method, param=fmt(params), line_id=it.id,
                                 category=it.category, hyp=hyp, ref=it.text,
                                 cer=round(cer(hyp, it.text), 4), ms=round(ms, 1)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=list(CFG.datasets), default="thai-ocr-evaluation")
    ap.add_argument("--no-crops", action="store_true")
    a = ap.parse_args()
    out = CFG.out_dir / a.data
    out.mkdir(parents=True, exist_ok=True)
    rows = run(load_items(CFG.datasets[a.data]), out, not a.no_crops)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print_table(rows, ORDER, f"{a.data} — all")
    for cat in sorted({r["category"] for r in rows}):
        print_table([r for r in rows if r["category"] == cat], ORDER, f"{a.data} — {cat}")
    print(f"\nresults -> {out / 'results.csv'}")


if __name__ == "__main__":
    main()
