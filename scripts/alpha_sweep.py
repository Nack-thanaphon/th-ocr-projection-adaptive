"""Alpha sweep 0.1..0.6 for adaptive on the TUNE split only (clean), tight and CRAFT boxes.
Then score the chosen alpha once on held-out. -> out/craft-stress-20261111/alpha_sweep.json"""
import json, sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tbr.config import CFG
from tbr.dataio.boxes import load_items
from scripts.rerun_heldout_v2 import split_of, load_craft, eval_lines, mean

items = load_items(CFG.datasets["thai-ocr-evaluation"]); craft = load_craft()
gc = {str(it.image): cv2.imread(str(it.image), cv2.IMREAD_GRAYSCALE) for it in items}
tune = [it for it in items if it.text.strip() and split_of(it.id) == "tune"]
test = [it for it in items if it.text.strip() and split_of(it.id) == "test"]
res = {}
for src in ("tight", "craft"):
    grid = []
    for a in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        c = mean([r["cer"] for r in eval_lines(tune, "adaptive", {"alpha": a}, src, craft, gc, items)])
        grid.append(dict(alpha=a, tune_cer=c)); print(src, a, c, flush=True)
    best = min(grid, key=lambda d: (d["tune_cer"], d["alpha"]))
    tc = mean([r["cer"] for r in eval_lines(test, "adaptive", {"alpha": best["alpha"]}, src, craft, gc, items)])
    res[src] = dict(grid=grid, best_alpha=best["alpha"], best_tune_cer=best["tune_cer"], test_cer_at_best=tc,
                    n_tune=len(tune), n_test=len(test))
    print(src, "best", best, "test", tc, flush=True)
out = CFG.out_dir / "craft-stress-20261111" / "alpha_sweep.json"
out.write_text(json.dumps(res, indent=1)); print("saved", out)
