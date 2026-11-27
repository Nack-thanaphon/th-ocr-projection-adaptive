"""Oracle-crop upper bound + error breakdown (2026-11-22).

Writes ONLY to out/oracle-20261122/. Reuses the held-out split, conditions,
OCR wrapper and per-line results of the 2026-11-12 rerun; changes no source file
and does not retune anything.

1. Oracle crop: OCR the ground-truth ink box (full_box) of each held-out line with
   the same tbr.ocr wrapper -> the best CER that box refinement alone can reach.
2. Error breakdown: align hyp vs GT per character (Levenshtein ops) and split edits
   into Thai above/below marks (vowels + tone marks, the part a crop can lose) vs
   all other characters (misreads the crop cannot fix).
"""
from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.eval.cer import cer
from tbr.ocr import ocr
from run_experiment import crop
from scripts.rerun_heldout_v2 import split_of
from scripts.craft_stress import build_conditions
from scripts.word_assembly import wer

SRC = CFG.out_dir / "rerun-20261112" / "per_line.json"
OUT = CFG.out_dir / "oracle-20261122"
METHODS = ["craft", "craft_adaptive", "proj", "proj_adaptive", "proj_symmetric", "proj_asymmetric"]

# Thai marks written above or below the base consonant (what a tight crop can cut off)
MARKS = set("ัิีึืฺุู็่้๊๋์ํ๎")


def norm(s: str) -> str:
    """Same normalisation as tbr.eval.cer: NFC, whitespace removed."""
    return "".join(unicodedata.normalize("NFC", s or "").split())


def edit_ops(hyp: str, ref: str):
    """Levenshtein alignment -> list of (op, ref_char, hyp_char)."""
    a, b = norm(ref), norm(hyp)
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
            )
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                ops.append(("sub", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", a[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", b[j - 1]))
            j -= 1
    return ops, len(a)


def classify(ops):
    """mark = an edit that involves a Thai above/below mark on either side."""
    c = Counter()
    for op, r, h in ops:
        kind = "mark" if (r in MARKS or h in MARKS) else "other"
        c[kind] += 1
        c[f"{kind}_{op}"] += 1
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    per_line = json.loads(SRC.read_text())
    items = [it for it in load_items(CFG.datasets["thai-ocr-evaluation"]) if it.text.strip()]
    test_ids = {it.id for it in items if split_of(it.id) == "test"}
    assert len(test_ids) == 30

    # ---- 1. oracle crop on the same pages/conditions as the rerun ----
    conds = build_conditions(items)
    oracle = {}
    for cname in ("clean", "tight"):
        for pg in conds[cname]:
            for it, full, _tight in pg["lines"]:
                if it.id not in test_ids:
                    continue
                hyp = ocr(crop(pg["gray"], full))
                oracle[(cname, it.id)] = dict(
                    box=list(map(int, full)), hyp=hyp,
                    cer=round(cer(hyp, it.text), 4), wer=round(wer(hyp, it.text), 4),
                )
        print(f"oracle OCR done: {cname}", flush=True)

    # ---- 2. breakdown per method (incl. oracle) ----
    rows, agg = [], {}
    for rec in per_line:
        key = (rec["cond"], rec["line_id"])
        rec = dict(rec)
        rec["oracle"] = oracle[key]
        for m in METHODS + ["oracle"]:
            ops, n_ref = edit_ops(rec[m]["hyp"], rec["gt"])
            c = classify(ops)
            a = agg.setdefault(f"{rec['cond']}|{m}", Counter())
            a["lines"] += 1
            a["ref_chars"] += n_ref
            a["edits"] += len(ops)
            a.update(c)
            a["cer_sum"] += rec[m]["cer"]
            a["wer_sum"] += rec[m]["wer"]
            rows.append(dict(cond=rec["cond"], line_id=rec["line_id"], method=m,
                             gt=rec["gt"], hyp=rec[m]["hyp"], cer=rec[m]["cer"],
                             edits=len(ops), mark_edits=c["mark"], other_edits=c["other"]))

    summary = {}
    for k, a in sorted(agg.items()):
        summary[k] = dict(
            n=a["lines"],
            cer=round(a["cer_sum"] / a["lines"], 4),
            wer=round(a["wer_sum"] / a["lines"], 4),
            ref_chars=a["ref_chars"],
            edits=a["edits"],
            mark_edits=a["mark"],
            other_edits=a["other"],
            mark_share=round(a["mark"] / a["edits"], 3) if a["edits"] else None,
            micro_cer=round(a["edits"] / a["ref_chars"], 4),
            mark_micro_cer=round(a["mark"] / a["ref_chars"], 4),
            other_micro_cer=round(a["other"] / a["ref_chars"], 4),
            mark_del=a["mark_del"], mark_sub=a["mark_sub"], mark_ins=a["mark_ins"],
        )

    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    (OUT / "per_line_errors.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (OUT / "oracle_per_line.json").write_text(json.dumps(
        [dict(cond=c, line_id=i, **v) for (c, i), v in sorted(oracle.items())],
        ensure_ascii=False, indent=1))

    hdr = f"{'cond|method':28} {'CER':>7} {'WER':>7} {'edits':>6} {'mark':>5} {'other':>6} {'mark%':>6} {'markCER':>8} {'othCER':>7}"
    print(hdr)
    for k, s in summary.items():
        print(f"{k:28} {s['cer']:7.4f} {s['wer']:7.4f} {s['edits']:6d} {s['mark_edits']:5d} "
              f"{s['other_edits']:6d} {s['mark_share'] or 0:6.3f} {s['mark_micro_cer']:8.4f} {s['other_micro_cer']:7.4f}")


if __name__ == "__main__":
    main()
