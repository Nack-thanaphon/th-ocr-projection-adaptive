"""Summarise out/craft-stress-20261111/results.csv -> summary.json + printed tables."""
import csv, json
from collections import defaultdict
from pathlib import Path
O = Path(__file__).resolve().parent.parent / "out/craft-stress-20261111"
rows = list(csv.DictReader(open(O / "results.csv", encoding="utf-8")))
B = lambda s: s == "True"
conds = ["clean", "lowres", "blur", "scan", "skew", "tight", "tight_scan"]
meths = ["none", "symmetric", "asymmetric", "adaptive"]
m = lambda v: round(sum(v) / len(v), 4) if v else None
oracle = {(r["cond"], r["line_id"]): float(r["cer"]) for r in rows if r["method"] == "full_box"}
S = {"timing_ms_per_line": json.load(open(O / "timing.json"))["timing_ms_per_line"], "by": {}}
for subset in ("test", "real_document", "all"):
    for det in ("craft", "proj", "tess"):
        print(f"\n== det={det} subset={subset}  (CER; clip/cut over same lines)")
        print(f"{'cond':11} n  clip  cut  clipA  " + " ".join(f"{x:>10}" for x in meths + ["full_box"]))
        for c in conds:
            sel = [r for r in rows if r["cond"] == c and r["det"] == det and
                   (subset == "all" or r["split"] == subset or r["category"] == subset)]
            line = {r["line_id"]: r for r in sel if r["method"] == "none"}
            n = len(line)
            cl = m([B(r["clip"]) for r in line.values()]); cu = m([B(r["cut"]) for r in line.values()])
            ca = m([B(r["clip_after_adaptive"]) for r in line.values()])
            cers = {k: m([float(r["cer"]) for r in sel if r["method"] == k]) for k in meths}
            cers["full_box"] = m([oracle[(c, i)] for i in line])
            # CER restricted to lines CRAFT/detector actually clipped
            clipped = [i for i, r in line.items() if B(r["clip"])]
            cclip = {k: m([float(r["cer"]) for r in sel if r["method"] == k and r["line_id"] in clipped]) for k in ("none", "adaptive")}
            S["by"][f"{det}|{subset}|{c}"] = dict(n=n, clip_rate=cl, cut_rate=cu, clip_rate_after_adaptive=ca,
                                                 cer=cers, n_clipped=len(clipped), cer_on_clipped=cclip)
            print(f"{c:11}{n:2} {cl:5.2f} {cu:4.2f} {ca:5.2f}  " + " ".join(f"{cers[k]:10.3f}" for k in meths + ["full_box"])
                  + f"   | clipped n={len(clipped)} none={cclip['none']} adapt={cclip['adaptive']}")
S["alpha_sweep"] = json.load(open(O / "alpha_sweep.json"))
(O / "summary.json").write_text(json.dumps(S, indent=1)); print("\n", S["timing_ms_per_line"])

# ---- stricter clip measures: >15% of line height, and 'harmful' clip (CER none > full_box + 0.05)
full = {(r["cond"], r["line_id"]): (list(map(int, r["box"].strip("[]").split(","))), float(r["cer"]))
        for r in rows if r["method"] == "full_box"}
print("\nstrict clip (>15% h) / harmful clip rate, all 58 lines")
for det in ("craft", "proj", "tess"):
    for c in conds:
        sel = [r for r in rows if r["cond"] == c and r["det"] == det and r["method"] == "none"]
        st = hf = 0
        for r in sel:
            x, y, w, h = map(int, r["box"].strip("[]").split(",")); (fx, fy, fw, fh), fc = full[(c, r["line_id"])]
            t = 0.15 * fh; s = fy < y - t or fy + fh > y + h + t; st += s
            hf += B(r["clip"]) and float(r["cer"]) > fc + 0.05
        S["by"][f"{det}|all|{c}"].update(strict_clip_rate=round(st / len(sel), 4), harmful_clip_rate=round(hf / len(sel), 4))
        print(f"{det:6}{c:11} strict={st/len(sel):.2f} harmful={hf/len(sel):.2f}")
(O / "summary.json").write_text(json.dumps(S, indent=1))
