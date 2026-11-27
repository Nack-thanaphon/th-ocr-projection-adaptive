"""Word assembly / correction post-OCR stage (2026-11-11), CPU only, no API.
Pipelines on the seed-42 split (tune 28 / test 30), conditions clean + tight (3-line pages, 2px gap):
  A = CRAFT + Tesseract            B = projection + adaptive(alpha=0.3) + Tesseract
  C = A + correction               D = B + correction
Correction: pythainlp.util.normalize + whitespace cleanup, then newmm tokens; Thai-only tokens that are
not in the PyThaiNLP dictionary and have length >= MINLEN go through pythainlp.spell.correct (Norvig).
MINLEN (and norm-only vs spell) chosen on the TUNE lines only (clean, A+B averaged).
Usage: .venv/bin/python scripts/word_assembly.py -> out/word-assembly-20261111/"""
from __future__ import annotations
import csv, json, re, resource, sys, time
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.eval.cer import cer, levenshtein
from tbr.methods import METHODS
from tbr.ocr import ocr
from run_experiment import crop
from scripts.rerun_heldout_v2 import split_of
from scripts.craft_stress import build_conditions, det_craft, det_proj, match
from pythainlp.tokenize import word_tokenize
from pythainlp.spell import correct
from pythainlp.util import normalize
from pythainlp.corpus import thai_words

OUT = CFG.out_dir / "word-assembly-20261111"
THAI = re.compile(r"^[\u0E00-\u0E7F]+$")
MB = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)  # macOS: bytes
mem = {"start_MB": MB()}
DICT = set(thai_words()); correct("ทดสอบ")   # warm up spell model
mem["after_pythainlp_MB"] = MB()

def tok(s): return [t for t in word_tokenize("".join(normalize(s).split()), engine="newmm") if t.strip()]
def wer(h, r): rt = tok(r); return levenshtein(tok(h), rt) / max(1, len(rt))

def fix(text, mode, minlen):
    t = " ".join(normalize(text).split())
    if mode == "norm": return t
    out = []
    for w in word_tokenize(t, engine="newmm", keep_whitespace=True):
        if THAI.match(w) and len(w) >= minlen and w not in DICT:
            w = correct(w)
        out.append(w)
    return "".join(out)

def ocr_lines(pages, sel_ids):
    """-> {(pipeline, line_id): dict(hyp, det_ms, ref_ms, ocr_ms)} for A (craft) and B (proj+adaptive)."""
    res = {}
    for pg in pages:
        lines = [l for l in pg["lines"] if l[0].id in sel_ids]
        if not lines: continue
        g = pg["gray"]; H, W = g.shape; n = len(pg["lines"])
        for p, det in (("A", det_craft), ("B", det_proj)):
            t = time.perf_counter(); bs = det(g); det_ms = (time.perf_counter() - t) * 1000 / n
            boxes = {i.id: match(bs, full, H, W) for i, full, _ in pg["lines"]}
            for it, full, _ in lines:
                b0 = boxes[it.id] or (0, 0, W, H); ref_ms = 0.0
                if p == "B":
                    t = time.perf_counter()
                    b0 = METHODS["adaptive"](b0, H, gray=g, neighbors=[v for k, v in boxes.items() if k != it.id and v], alpha=0.3)
                    ref_ms = (time.perf_counter() - t) * 1000
                t = time.perf_counter(); hyp = ocr(crop(g, b0)); ocr_ms = (time.perf_counter() - t) * 1000
                res[(p, it.id)] = dict(hyp=hyp, ref=it.text, det_ms=det_ms, ref_ms=ref_ms, ocr_ms=ocr_ms, category=it.category)
    return res

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = [it for it in load_items(CFG.datasets["thai-ocr-evaluation"]) if it.text.strip()]
    tune = {it.id for it in items if split_of(it.id) == "tune"}; test = {it.id for it in items if split_of(it.id) == "test"}
    conds = build_conditions(items)
    # ---- choose correction setting on TUNE (clean) only
    raw_t = ocr_lines(conds["clean"], tune); mem["after_ocr_MB"] = MB()
    grid = []
    for mode, minlen in [("norm", 0)] + [("spell", k) for k in (2, 3, 4, 5)]:
        d = [cer(fix(r["hyp"], mode, minlen), r["ref"]) - cer(r["hyp"], r["ref"]) for r in raw_t.values()]
        grid.append(dict(mode=mode, minlen=minlen, tune_delta_cer=round(sum(d) / len(d), 4)))
    best = min(grid, key=lambda g: (g["tune_delta_cer"], g["mode"] != "norm", -g["minlen"]))
    print("tune grid", grid, "best", best, flush=True)
    # ---- held-out
    rows = []
    for cname in ("clean", "tight"):
        raw = ocr_lines(conds[cname], test)
        for (p, lid), r in raw.items():
            t = time.perf_counter(); fx = fix(r["hyp"], best["mode"], best["minlen"]); c_ms = (time.perf_counter() - t) * 1000
            base = dict(cond=cname, line_id=lid, category=r["category"], ref=r["ref"], det_ms=round(r["det_ms"], 2),
                        refine_ms=round(r["ref_ms"], 2), ocr_ms=round(r["ocr_ms"], 1))
            rows.append(dict(base, pipeline=p, hyp=r["hyp"], cer=round(cer(r["hyp"], r["ref"]), 4), wer=round(wer(r["hyp"], r["ref"]), 4), corr_ms=0.0))
            rows.append(dict(base, pipeline={"A": "C", "B": "D"}[p], hyp=fx, cer=round(cer(fx, r["ref"]), 4), wer=round(wer(fx, r["ref"]), 4), corr_ms=round(c_ms, 2)))
        print("done", cname, flush=True)
    mem["peak_MB"] = MB()
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    avg = lambda v: round(sum(v) / len(v), 4)
    S = dict(correction=best, tune_grid=grid, memory=mem, n_test=len(test), by={})
    ex = []
    for cname in ("clean", "tight"):
        for p in "ABCD":
            sel = [r for r in rows if r["cond"] == cname and r["pipeline"] == p]
            S["by"][f"{cname}|{p}"] = dict(n=len(sel), cer=avg([r["cer"] for r in sel]), wer=avg([r["wer"] for r in sel]),
                **{k: round(sorted(r[k] for r in sel)[len(sel) // 2], 2) for k in ("det_ms", "refine_ms", "ocr_ms", "corr_ms")})
        for raw, cor in (("A", "C"), ("B", "D")):
            R = {r["line_id"]: r for r in rows if r["cond"] == cname and r["pipeline"] == raw}
            Cc = {r["line_id"]: r for r in rows if r["cond"] == cname and r["pipeline"] == cor}
            cnt = dict(better=0, worse=0, same=0, changed_text=0)
            for lid in R:
                d = Cc[lid]["cer"] - R[lid]["cer"]
                cnt["better" if d < -1e-9 else "worse" if d > 1e-9 else "same"] += 1
                cnt["changed_text"] += "".join(Cc[lid]["hyp"].split()) != "".join(R[lid]["hyp"].split())
                if "".join(Cc[lid]["hyp"].split()) != "".join(R[lid]["hyp"].split()):
                    ex.append(dict(cond=cname, pipeline=f"{raw}->{cor}", line_id=lid, gt=R[lid]["ref"], raw=R[lid]["hyp"],
                                   corrected=Cc[lid]["hyp"], cer_raw=R[lid]["cer"], cer_corr=Cc[lid]["cer"]))
            S["by"][f"{cname}|{raw}->{cor}"] = cnt
    (OUT / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "examples.json").write_text(json.dumps(ex, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(S, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
