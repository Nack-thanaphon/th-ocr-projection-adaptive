"""Re-run heldout eval with adaptive v2; also score adaptive_v1 + full_box oracle.
Saves heldout_{tight,craft}_all_tesseract_v2.json without overwriting the originals.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.eval.cer import cer
from tbr.methods import METHODS, param_grid
from tbr.methods.adaptive import adaptive_v1
from tbr.ocr import ocr
from run_experiment import crop

SPLIT_SEED, TUNE_FRAC = 42, 0.5
OUT = CFG.out_dir / "thai-ocr-evaluation"


def split_of(line_id: str) -> str:
    h = int(hashlib.sha256(f"{SPLIT_SEED}:{line_id}".encode()).hexdigest(), 16) % 10000
    return "tune" if h < TUNE_FRAC * 10000 else "test"


def mean(v):
    return round(sum(v) / len(v), 4) if v else None


def load_craft():
    f = CFG.datasets["thai-ocr-evaluation"].parent / "boxes_craft.json"
    return json.loads(f.read_text())["items"] if f.exists() else {}


def base_box(it, src, craft):
    if src == "craft":
        b = craft.get(it.id)
        if not b:
            raise SystemExit(f"missing CRAFT box for {it.id}")
        return tuple(b)
    return tuple(it.tight_box)


def neighbors(it, items, src, craft):
    return [base_box(o, src, craft) for o in items if o.image == it.image and o is not it]


def refine(method, box0, gray, nbs, params):
    if method == "adaptive_v1":
        return adaptive_v1(box0, gray.shape[0], gray=gray, neighbors=nbs, **params)
    if method == "oracle_full_box":
        raise RuntimeError("oracle uses Item.full_box, not refine()")
    return METHODS[method](box0, gray.shape[0], gray=gray, neighbors=nbs, **params)


def eval_lines(sel, method, params, src, craft, gray_cache, items):
    rows = []
    for it in sel:
        g = gray_cache[str(it.image)]
        if method == "oracle_full_box":
            box = tuple(it.full_box)
        else:
            box = refine(method, base_box(it, src, craft), g, neighbors(it, items, src, craft), params)
        hyp = ocr(crop(g, box))
        rows.append(dict(line_id=it.id, category=it.category, split=split_of(it.id),
                         cer=round(cer(hyp, it.text), 4), hyp=hyp, ref=it.text, box=list(box)))
    return rows


def heldout(items, craft, gray_cache, box_source: str):
    tune = [it for it in items if it.text.strip() and split_of(it.id) == "tune"]
    test = [it for it in items if it.text.strip() and split_of(it.id) == "test"]
    # Methods matching original heldout + adaptive_v1 for old-vs-new table
    method_list = ["original", "symmetric", "asymmetric", "adaptive", "adaptive_v1"]
    out = []
    for m in method_list:
        grid_params = param_grid("adaptive" if m == "adaptive_v1" else m)
        grid = []
        for p in grid_params:
            c = mean([r["cer"] for r in eval_lines(tune, m, p, box_source, craft, gray_cache, items)]) or 0
            grid.append((c, p))
        tc, bp = min(grid, key=lambda t: t[0])
        test_rows = eval_lines(test, m, bp, box_source, craft, gray_cache, items)
        out.append(dict(method=m, best_params=bp, tune_cer=tc,
                        test_cer=mean([r["cer"] for r in test_rows]),
                        grid=[dict(params=p, tune_cer=c) for c, p in grid]))
        print(f"  [{box_source}] {m}: best={bp} tune={tc} test={out[-1]['test_cer']}", flush=True)

    # Oracle: full_box on the SAME 30 test lines (no tuning)
    oracle_rows = eval_lines(test, "oracle_full_box", {}, box_source, craft, gray_cache, items)
    oracle = dict(method="oracle_full_box", best_params={}, tune_cer=None,
                  test_cer=mean([r["cer"] for r in oracle_rows]),
                  grid=[], n_test=len(oracle_rows))
    print(f"  [{box_source}] oracle_full_box: test={oracle['test_cer']}", flush=True)
    out.append(oracle)

    res = dict(seed=SPLIT_SEED, tune_frac=TUNE_FRAC, n_tune=len(tune), n_test=len(test),
               category=None, box_source=box_source, filter="all", threshold=0.0,
               engine="tesseract", note="adaptive=v2 (full-component); adaptive_v1=old band-only",
               results=out)
    path = OUT / f"heldout_{box_source}_all_tesseract_v2.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"saved {path}", flush=True)
    return res


def main():
    import cv2
    items = load_items(CFG.datasets["thai-ocr-evaluation"])
    craft = load_craft()
    gray_cache = {}
    for it in items:
        p = str(it.image)
        if p not in gray_cache:
            gray_cache[p] = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    OUT.mkdir(parents=True, exist_ok=True)
    # Confirm originals untouched
    for name in ["heldout_tight_all_tesseract.json", "heldout_craft_all_tesseract.json"]:
        assert (OUT / name).exists(), name
    print("=== TIGHT ===", flush=True)
    heldout(items, craft, gray_cache, "tight")
    print("=== CRAFT ===", flush=True)
    heldout(items, craft, gray_cache, "craft")


if __name__ == "__main__":
    main()
