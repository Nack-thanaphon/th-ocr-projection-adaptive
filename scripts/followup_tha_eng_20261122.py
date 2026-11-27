"""Follow-up to lang-20261122 (2026-11-22). Writes ONLY to out/followup-20261122/.

Part 1  Confirm the OCR language on the TUNE split (28 lines, clean + tight, CRAFT / proj+adaptive /
        oracle boxes): tha vs tha+eng. The held-out comparison was looked at first, so the choice must
        also hold on tune to be reportable.
Part 2  Post-OCR correction on top of tha+eng output: normalize / spell5 / ctx_tnc / ctx_wcb.
        Fixes vs postproc-20261122: Thai digits (๐-๙) are never edited; wider tau grid.
        tau chosen on TUNE (tha+eng hyps), applied unchanged to held-out (tha+eng hyps from lang-20261122).
Part 3  Why proj+adaptive loses to CRAFT on tight pages under tha+eng: per-line box geometry vs the
        ground-truth ink box (full_box) and vs the neighbouring lines' ink boxes, plus example crops.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytesseract

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pythainlp.util import normalize

import scripts.postproc_context_20261122 as pp
from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.eval.cer import cer
from tbr.methods import METHODS
from run_experiment import crop
from scripts.craft_stress import build_conditions, det_craft, det_proj, match
from scripts.rerun_heldout_v2 import split_of
from scripts.word_assembly import wer

OUT = CFG.out_dir / "followup-20261122"
LANG_TEST = CFG.out_dir / "lang-20261122" / "per_line.json"
RERUN = CFG.out_dir / "rerun-20261112" / "per_line.json"
LANGS = ["tha", "tha+eng"]
ALPHA = 0.3
TAUS = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 1e9]  # 1e9 = never edit
N_BOOT, SEED = 10000, 20261122
THAI_DIGIT = re.compile(r"[๐-๙]")

pytesseract.pytesseract.tesseract_cmd = CFG.tesseract_cmd

# Part 2 fix: never edit a token that contains a Thai digit (postproc-20261122 turned ๑๑ into กา)
_orig_candidates = pp.candidates
pp.candidates = lambda w: () if THAI_DIGIT.search(w) else _orig_candidates(w)


def run_ocr(img, lang):
    return pytesseract.image_to_string(img, lang=lang, config=f"--psm {CFG.psm} --oem {CFG.oem}").strip()


def mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


def boot(d):
    rng = random.Random(SEED)
    n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return [round(ms[int(0.025 * N_BOOT)], 4), round(ms[int(0.975 * N_BOOT) - 1], 4)]


# ------------------------------------------------------------------ part 1
def tune_rows(items, tune_ids):
    cache = OUT / "tune_rows.json"
    if cache.exists():
        return json.loads(cache.read_text())
    rows = []
    conds = build_conditions(items)
    for cname in ("clean", "tight"):
        for pg in conds[cname]:
            lines = [l for l in pg["lines"] if l[0].id in tune_ids]
            if not lines:
                continue
            g = pg["gray"]
            H, W = g.shape
            bc = {i.id: match(det_craft(g), full, H, W) for i, full, _ in pg["lines"]}
            bp = {i.id: match(det_proj(g), full, H, W) for i, full, _ in pg["lines"]}
            for it, full, _ in lines:
                b_c = bc[it.id] or (0, 0, W, H)
                b_p = bp[it.id] or (0, 0, W, H)
                nbs = [v for k, v in bp.items() if k != it.id and v]
                b_pa = METHODS["adaptive"](b_p, H, gray=g, neighbors=nbs, alpha=ALPHA)
                for m, box in (("craft", b_c), ("proj_adaptive", b_pa), ("oracle", full)):
                    img = crop(g, box)
                    rec = dict(cond=cname, line_id=it.id, method=m, gt=it.text, box=list(map(int, box)))
                    for lang in LANGS:
                        hyp = run_ocr(img, lang)
                        rec[lang] = dict(hyp=hyp, cer=round(cer(hyp, it.text), 4), wer=round(wer(hyp, it.text), 4))
                    rows.append(rec)
        print(f"part1 tune OCR done: {cname}", flush=True)
    cache.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    return rows


def part1(tune):
    res = {}
    for cond in ("clean", "tight"):
        for m in ("craft", "proj_adaptive", "oracle"):
            rs = [r for r in tune if r["cond"] == cond and r["method"] == m]
            d = [r["tha+eng"]["cer"] - r["tha"]["cer"] for r in rs]
            res[f"{cond}|{m}"] = dict(
                n=len(rs),
                tha=dict(cer=mean(r["tha"]["cer"] for r in rs), wer=mean(r["tha"]["wer"] for r in rs)),
                tha_eng=dict(cer=mean(r["tha+eng"]["cer"] for r in rs), wer=mean(r["tha+eng"]["wer"] for r in rs)),
                delta_mean=mean(d), delta_ci95=boot(d),
                better=sum(x < -1e-9 for x in d), worse=sum(x > 1e-9 for x in d),
            )
    return res


# ------------------------------------------------------------------ part 2
def part2(tune, test):
    lms = {"ctx_tnc": pp.TncBigram()}
    try:
        lms["ctx_wcb"] = pp.WangchanPLL()
    except Exception as e:
        print("WangchanBERTa unavailable:", e, flush=True)

    tune_in = [dict(cond=r["cond"], line_id=r["line_id"], method=r["method"], gt=r["gt"], hyp=r["tha+eng"]["hyp"])
               for r in tune if r["method"] in ("craft", "proj_adaptive")]
    test_in = [dict(cond=r["cond"], line_id=r["line_id"], method=r["method"], gt=r["gt"], hyp=r["tha+eng"]["hyp"])
               for r in test]
    for name, lm in lms.items():
        t = time.time()
        for r in tune_in + test_in:
            r.setdefault("prop", {})[name] = pp.ctx_proposals(r["hyp"], lm)
        print(f"part2 {name}: proposals in {time.time() - t:.0f}s", flush=True)

    chosen, grids = {}, {}
    for name in lms:
        grid = []
        for tau in TAUS:
            d = [cer(pp.replay(*r["prop"][name], tau)[0], r["gt"]) - cer(r["hyp"], r["gt"]) for r in tune_in]
            grid.append(dict(tau=tau, tune_delta_cer=round(sum(d) / len(d), 4)))
        best = min(grid, key=lambda g: (g["tune_delta_cer"], -g["tau"]))
        chosen[name], grids[name] = best["tau"], grid
        print(f"part2 {name} tune grid -> tau={best['tau']}  {grid}", flush=True)

    # spell5 on tune for reference (it has no parameter here; minlen=5 came from rerun-20261112)
    tune_norm = mean(cer(" ".join(normalize(r["hyp"]).split()), r["gt"]) - cer(r["hyp"], r["gt"]) for r in tune_in)
    tune_spell = mean(cer(pp.spell5(r["hyp"]), r["gt"]) - cer(r["hyp"], r["gt"]) for r in tune_in)

    variants = ["raw", "norm", "spell5"] + list(lms)
    per_line, changes = [], []
    for r in test_in:
        out = {"raw": r["hyp"], "norm": " ".join(normalize(r["hyp"]).split()), "spell5": pp.spell5(r["hyp"])}
        for name in lms:
            s, ch = pp.replay(*r["prop"][name], chosen[name])
            out[name] = s
            changes += [dict(cond=r["cond"], line_id=r["line_id"], method=r["method"], variant=name, gt=r["gt"], **c)
                        for c in ch]
        rec = dict(cond=r["cond"], line_id=r["line_id"], method=r["method"], gt=r["gt"])
        for v in variants:
            rec[v] = dict(hyp=out[v], cer=round(cer(out[v], r["gt"]), 4), wer=round(wer(out[v], r["gt"]), 4))
        per_line.append(rec)

    summary = {}
    for cond in ("clean", "tight"):
        for m in ("craft", "proj_adaptive", "oracle"):
            rs = [p for p in per_line if p["cond"] == cond and p["method"] == m]
            s = {}
            for v in variants:
                d = [p[v]["cer"] - p["raw"]["cer"] for p in rs]
                s[v] = dict(cer=mean(p[v]["cer"] for p in rs), wer=mean(p[v]["wer"] for p in rs),
                            better=sum(x < -1e-9 for x in d), worse=sum(x > 1e-9 for x in d),
                            ci95=boot(d) if v != "raw" else None)
            summary[f"{cond}|{m}"] = s
    return dict(chosen_tau=chosen, tune_grids=grids, tune_delta_norm=tune_norm, tune_delta_spell5=tune_spell,
                results=summary), per_line, changes


# ------------------------------------------------------------------ part 3
def geom(box, full):
    """Signed edge offsets (px) of box vs ground-truth ink box; + = box extends beyond the ink."""
    x, y, w, h = box
    fx, fy, fw, fh = full
    return dict(top=fy - y, bottom=(y + h) - (fy + fh), left=fx - x, right=(x + w) - (fx + fw), fh=fh)


def overlap_rows(box, other_fulls):
    """Rows of the box that fall inside a neighbouring line's ink box (neighbour text pulled in)."""
    x, y, w, h = box
    tot = 0
    for fx, fy, fw, fh in other_fulls:
        tot += max(0, min(y + h, fy + fh) - max(y, fy))
    return tot


def part3(items, test_lang):
    conds = build_conditions(items)
    pages = {}
    for pg in conds["tight"]:
        for it, full, _ in pg["lines"]:
            pages[it.id] = (pg, full)
    by = {}
    for r in test_lang:
        if r["cond"] == "tight":
            by.setdefault(r["line_id"], {})[r["method"]] = r
    rerun = {r["line_id"]: r for r in json.loads(RERUN.read_text()) if r["cond"] == "tight"}

    ex_dir = OUT / "tight_examples"
    ex_dir.mkdir(exist_ok=True)
    rows = []
    for lid, ms in sorted(by.items()):
        pg, full = pages[lid]
        others = [f for it, f, _ in pg["lines"] if it.id != lid]
        rec = dict(line_id=lid, gt=ms["craft"]["gt"], page_n_lines=len(pg["lines"]))
        for m in ("craft", "proj_adaptive"):
            box = rerun[lid][m]["box"]
            g = geom(box, full)
            rec[m] = dict(box=box, cer=ms[m]["tha+eng"]["cer"], hyp=ms[m]["tha+eng"]["hyp"],
                          top=g["top"], bottom=g["bottom"], fh=g["fh"],
                          neighbour_rows=overlap_rows(box, others),
                          clipped_rows=max(0, -g["top"]) + max(0, -g["bottom"]))
        rec["delta"] = round(rec["proj_adaptive"]["cer"] - rec["craft"]["cer"], 4)
        rows.append(rec)
        if abs(rec["delta"]) > 1e-9:
            g = pg["gray"]
            vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            for m, col in (("craft", (40, 140, 40)), ("proj_adaptive", (38, 92, 196))):
                x, y, w, h = rec[m]["box"]
                cv2.rectangle(vis, (x, y), (x + w - 1, y + h - 1), col, 1)
            fx, fy, fw, fh = full
            cv2.rectangle(vis, (fx, fy), (fx + fw - 1, fy + fh - 1), (0, 0, 200), 1)
            tag = "worse" if rec["delta"] > 0 else "better"
            cv2.imwrite(str(ex_dir / f"{tag}_{lid}.png"), cv2.resize(vis, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))

    worse = [r for r in rows if r["delta"] > 1e-9]
    better = [r for r in rows if r["delta"] < -1e-9]

    def agg(sel, m, key):
        return mean(r[m][key] for r in sel)

    summ = dict(
        n=len(rows), worse=len(worse), better=len(better), same=len(rows) - len(worse) - len(better),
        mean_cer=dict(craft=agg(rows, "craft", "cer"), proj_adaptive=agg(rows, "proj_adaptive", "cer")),
        on_worse_lines={m: dict(neighbour_rows=agg(worse, m, "neighbour_rows"),
                                clipped_rows=agg(worse, m, "clipped_rows"),
                                top=agg(worse, m, "top"), bottom=agg(worse, m, "bottom"))
                        for m in ("craft", "proj_adaptive")},
        all_lines={m: dict(neighbour_rows=agg(rows, m, "neighbour_rows"),
                           clipped_rows=agg(rows, m, "clipped_rows"),
                           lines_with_neighbour_text=sum(r[m]["neighbour_rows"] > 0 for r in rows),
                           lines_clipped=sum(r[m]["clipped_rows"] > 0 for r in rows))
                   for m in ("craft", "proj_adaptive")},
    )
    return summ, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = [it for it in load_items(CFG.datasets["thai-ocr-evaluation"]) if it.text.strip()]
    tune_ids = {it.id for it in items if split_of(it.id) == "tune"}
    assert len(tune_ids) == 28

    tune = tune_rows(items, tune_ids)
    test_lang = json.loads(LANG_TEST.read_text())

    p1 = part1(tune)
    (OUT / "part1_lang_tune.json").write_text(json.dumps(p1, ensure_ascii=False, indent=1))
    print("\nPART 1 — tune split (n=28): tha vs tha+eng")
    for k, s in p1.items():
        print(f"  {k:22} CER {s['tha']['cer']:.4f} -> {s['tha_eng']['cer']:.4f}  WER {s['tha']['wer']:.4f} -> "
              f"{s['tha_eng']['wer']:.4f}  Δ {s['delta_mean']:+.4f} CI {s['delta_ci95']}  better/worse {s['better']}/{s['worse']}")

    p3, p3_rows = part3(items, test_lang)
    (OUT / "part3_tight.json").write_text(json.dumps(dict(summary=p3, lines=p3_rows), ensure_ascii=False, indent=1))
    print("\nPART 3 — tight, tha+eng, proj+adaptive vs CRAFT (held-out)")
    print(" ", json.dumps(p3, ensure_ascii=False))
    for r in p3_rows:
        if r["delta"] > 1e-9:
            c, p = r["craft"], r["proj_adaptive"]
            print(f"  WORSE {r['line_id']:12} Δ{r['delta']:+.3f}  craft top/bot {c['top']:+d}/{c['bottom']:+d} nb={c['neighbour_rows']}  "
                  f"proj top/bot {p['top']:+d}/{p['bottom']:+d} nb={p['neighbour_rows']} clip={p['clipped_rows']} fh={p['fh']}  "
                  f"GT={r['gt']!r} craft={c['hyp']!r} proj={p['hyp']!r}")

    p2, p2_rows, p2_changes = part2(tune, [r for r in test_lang])
    (OUT / "part2_postproc.json").write_text(json.dumps(p2, ensure_ascii=False, indent=1))
    (OUT / "part2_per_line.json").write_text(json.dumps(p2_rows, ensure_ascii=False, indent=1))
    (OUT / "part2_changes.json").write_text(json.dumps(p2_changes, ensure_ascii=False, indent=1))
    print(f"\nPART 2 — post-OCR on tha+eng; tau={p2['chosen_tau']}  tune Δ norm={p2['tune_delta_norm']} spell5={p2['tune_delta_spell5']}")
    vs = ["raw", "norm", "spell5", "ctx_tnc", "ctx_wcb"]
    for k, s in p2["results"].items():
        print(f"  {k:22} " + "  ".join(f"{v}={s[v]['cer']:.4f}({s[v]['better']}/{s[v]['worse']})" for v in vs if v in s))
    print(f"  changes on held-out: {len(p2_changes)}")
    for c in p2_changes:
        print(f"    {c['variant']:8} {c['cond']:5} {c['method']:13} {c['line_id']:12} {c['frm']} -> {c['to']} (gain {c['gain']})  GT: {c['gt']}")


if __name__ == "__main__":
    main()
