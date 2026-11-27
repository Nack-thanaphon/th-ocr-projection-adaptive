"""Reproduce + per-line readout for the 30 held-out lines (clean): CRAFT, CRAFT+adaptive(0.3),
projection, projection+adaptive(0.3), and the word_assembly correction on both.
Re-runs detection + OCR from scratch (does not read older results). -> out/repro-20261111/readout.json"""
import json, sys, time
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.eval.cer import cer
from tbr.methods import METHODS
from tbr.ocr import ocr
from run_experiment import crop
from scripts.rerun_heldout_v2 import split_of
from scripts.craft_stress import det_craft, det_proj, match
from scripts.word_assembly import fix, wer

OUT = CFG.out_dir / "repro-20261111"; OUT.mkdir(parents=True, exist_ok=True)
items = [it for it in load_items(CFG.datasets["thai-ocr-evaluation"]) if it.text.strip() and split_of(it.id) == "test"]
rows = []
for it in sorted(items, key=lambda i: i.id):
    g = cv2.imread(str(it.image), cv2.IMREAD_GRAYSCALE); H, W = g.shape
    r = dict(id=it.id, category=it.category, gt=it.text, img_hw=[H, W], full_box=list(it.full_box))
    for det, fn in (("craft", det_craft), ("proj", det_proj)):
        t = time.perf_counter(); b0 = match(fn(g), it.full_box, H, W) or (0, 0, W, H); r[f"{det}_det_ms"] = round((time.perf_counter() - t) * 1000, 2)
        ba = METHODS["adaptive"](b0, H, gray=g, neighbors=[], alpha=0.3)
        for name, b in ((det, b0), (det + "_adaptive", ba)):
            hyp = ocr(crop(g, b)); fx = fix(hyp, "spell", 5)
            r[name] = dict(box=list(map(int, b)), hyp=hyp, cer=round(cer(hyp, it.text), 4), wer=round(wer(hyp, it.text), 4),
                           corrected=fx, cer_corr=round(cer(fx, it.text), 4))
    rows.append(r)
m = lambda k, f="cer": round(sum(r[k][f] for r in rows) / len(rows), 4)
summ = {k: dict(cer=m(k), wer=m(k, "wer"), cer_corrected=m(k, "cer_corr")) for k in ("craft", "craft_adaptive", "proj", "proj_adaptive")}
(OUT / "readout.json").write_text(json.dumps(dict(summary=summ, n=len(rows), rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summ, indent=1))
