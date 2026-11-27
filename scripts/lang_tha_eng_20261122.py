"""OCR language: tha vs tha+eng on the same boxes (2026-11-22).

Writes ONLY to out/lang-20261122/. Same held-out lines, same boxes (CRAFT, proj+adaptive from
rerun-20261112, oracle full_box), same psm/oem/crop_border; only the Tesseract language changes.
Motivation: ~80% of the remaining CER sits in lines whose ground truth contains Latin letters or
digits, which lang=tha reads as Thai-looking characters.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pytesseract

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pythainlp.util import normalize

from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.eval.cer import cer
from run_experiment import crop
from scripts.craft_stress import build_conditions
from scripts.rerun_heldout_v2 import split_of
from scripts.word_assembly import wer

OUT = CFG.out_dir / "lang-20261122"
RERUN = CFG.out_dir / "rerun-20261112" / "per_line.json"
LANGS = ["tha", "tha+eng"]
METHODS = ["craft", "proj_adaptive", "oracle"]
LATIN = re.compile(r"[A-Za-z0-9]")
N_BOOT, SEED = 10000, 20261122

pytesseract.pytesseract.tesseract_cmd = CFG.tesseract_cmd


def run_ocr(img, lang):
    return pytesseract.image_to_string(img, lang=lang, config=f"--psm {CFG.psm} --oem {CFG.oem}").strip()


def boot(d):
    rng = random.Random(SEED)
    n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return [round(ms[int(0.025 * N_BOOT)], 4), round(ms[int(0.975 * N_BOOT) - 1], 4)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    per = {(r["cond"], r["line_id"]): r for r in json.loads(RERUN.read_text())}
    items = [it for it in load_items(CFG.datasets["thai-ocr-evaluation"]) if it.text.strip()]
    test_ids = {it.id for it in items if split_of(it.id) == "test"}
    conds = build_conditions(items)

    rows = []
    for cname in ("clean", "tight"):
        for pg in conds[cname]:
            g = pg["gray"]
            for it, full, _ in pg["lines"]:
                if it.id not in test_ids:
                    continue
                r = per[(cname, it.id)]
                boxes = {"craft": r["craft"]["box"], "proj_adaptive": r["proj_adaptive"]["box"], "oracle": list(full)}
                for m, box in boxes.items():
                    img = crop(g, box)
                    rec = dict(cond=cname, line_id=it.id, method=m, gt=it.text, has_latin=bool(LATIN.search(it.text)))
                    for lang in LANGS:
                        hyp = run_ocr(img, lang)
                        hn = " ".join(normalize(hyp).split())
                        rec[lang] = dict(hyp=hyp, cer=round(cer(hyp, it.text), 4), wer=round(wer(hyp, it.text), 4),
                                         cer_norm=round(cer(hn, it.text), 4), wer_norm=round(wer(hn, it.text), 4))
                    rows.append(rec)
        print(f"done {cname}", flush=True)

    # sanity: tha here must reproduce the rerun numbers (same boxes, same settings)
    mism = [(r["cond"], r["line_id"], r["method"]) for r in rows if r["method"] != "oracle"
            and abs(r["tha"]["cer"] - per[(r["cond"], r["line_id"])][r["method"]]["cer"]) > 1e-4]

    summary = {}
    for cond in ("clean", "tight"):
        for m in METHODS:
            rs = [r for r in rows if r["cond"] == cond and r["method"] == m]
            s = {"n": len(rs)}
            for lang in LANGS:
                for sub, sel in (("all", rs), ("latin_lines", [r for r in rs if r["has_latin"]]),
                                 ("thai_only_lines", [r for r in rs if not r["has_latin"]])):
                    s.setdefault(lang, {})[sub] = dict(
                        n=len(sel),
                        cer=round(sum(r[lang]["cer"] for r in sel) / len(sel), 4),
                        wer=round(sum(r[lang]["wer"] for r in sel) / len(sel), 4),
                        cer_norm=round(sum(r[lang]["cer_norm"] for r in sel) / len(sel), 4),
                        wer_norm=round(sum(r[lang]["wer_norm"] for r in sel) / len(sel), 4),
                    )
            d = [r["tha+eng"]["cer"] - r["tha"]["cer"] for r in rs]
            s["delta_tha_eng_minus_tha"] = dict(mean=round(sum(d) / len(d), 4), ci95=boot(d),
                                                better=sum(x < -1e-9 for x in d), worse=sum(x > 1e-9 for x in d))
            summary[f"{cond}|{m}"] = s

    (OUT / "summary.json").write_text(json.dumps(dict(reproduce_mismatches=mism, results=summary), ensure_ascii=False, indent=1))
    (OUT / "per_line.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    print("reproduce mismatches (tha vs rerun):", len(mism), mism[:5])
    print(f"{'cond|method':22} {'tha CER':>8} {'+eng CER':>9} {'tha WER':>8} {'+eng WER':>9} {'+eng+norm CER':>14}  Δ CI95  better/worse  | latin-lines tha→+eng | thai-only tha→+eng")
    for k, s in summary.items():
        a, b, dd = s["tha"]["all"], s["tha+eng"]["all"], s["delta_tha_eng_minus_tha"]
        print(f"{k:22} {a['cer']:8.4f} {b['cer']:9.4f} {a['wer']:8.4f} {b['wer']:9.4f} {b['cer_norm']:14.4f}  {dd['ci95']}  {dd['better']}/{dd['worse']}"
              f"  | {s['tha']['latin_lines']['cer']:.3f}→{s['tha+eng']['latin_lines']['cer']:.3f}"
              f" | {s['tha']['thai_only_lines']['cer']:.3f}→{s['tha+eng']['thai_only_lines']['cer']:.3f}")
    for r in rows:
        if r["cond"] == "clean" and r["method"] == "proj_adaptive" and r["has_latin"]:
            print(f"  {r['line_id']:12} GT={r['gt']!r:32} tha={r['tha']['hyp']!r:32} tha+eng={r['tha+eng']['hyp']!r}")


if __name__ == "__main__":
    main()
