"""Fresh held-out rerun for the 2026-11-12 presentation.

Writes ONLY to out/rerun-20261112/. Does not edit existing source files,
does not touch other out/ folders, does not call the web app or POST /api/heldout,
and does not retune parameters.

Reuses detection, tight-page construction, matching, and word-correction logic
from scripts/craft_stress.py, scripts/word_assembly.py, and scripts/rerun_heldout_v2.py.
"""
from __future__ import annotations

import csv
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.eval.cer import cer
from tbr.methods import METHODS
from tbr.ocr import ocr
from run_experiment import crop
from scripts.rerun_heldout_v2 import split_of
from scripts.craft_stress import build_conditions, det_craft, det_proj, match
from scripts.word_assembly import fix, wer

OUT = CFG.out_dir / "rerun-20261112"
FORBIDDEN = {
    "craft-fail-20261112",
    "craft-stress-20261111",
    "logs",
    "repro-20261111",
    "thai-ocr-evaluation",
    "word-assembly-20261111",
}
# Existing tuned params (tune split, clean / tight). Not retuned on held-out.
P_PROJ = dict(symmetric={"r": 0.2}, asymmetric={"rt": 0.2, "rb": 0.05}, adaptive={"alpha": 0.3})
ALPHA = 0.3
N_BOOT = 10000
BOOT_SEED = 20261112
PREV = {
    "clean|craft": {"cer": 0.2375, "wer": 0.7415, "wer_presented": 0.742},
    "clean|craft_adaptive": {"cer": 0.2625, "better_worse_same": [2, 3, 25]},
    "clean|proj_adaptive": {"cer": 0.2351, "wer": 0.6665, "wer_presented": 0.667},
    "tight|craft": {"cer": 0.3254, "wer": 0.8671, "wer_presented": 0.867},
    "tight|proj_adaptive": {"cer": 0.2847, "wer": 0.5907, "wer_presented": 0.591},
    "tight|craft_adaptive": {"cer": 0.6132, "cer_presented": 0.613},
    "latency": {"craft_ms": 40.29, "proj_ms": 0.22, "refine_ms": 0.20},
    "ram_mb": 1611.5,
}


def mb() -> float:
    # macOS ru_maxrss is in bytes (same convention as scripts/word_assembly.py).
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)


def mean(xs) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def median(xs) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[len(s) // 2], 2)


def count_bws(ours, base, eps=1e-9):
    better = worse = same = 0
    for a, b in zip(ours, base):
        d = a - b
        if d < -eps:
            better += 1
        elif d > eps:
            worse += 1
        else:
            same += 1
    return dict(better=better, worse=worse, same=same)


def bootstrap_ci(deltas, n_boot=N_BOOT, seed=BOOT_SEED, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(deltas)
    if n == 0:
        return dict(mean=None, ci95=[None, None], n_boot=0)
    arr = np.asarray(deltas, dtype=float)
    draws = rng.choice(arr, size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return dict(
        mean=round(float(arr.mean()), 6),
        ci95=[round(float(lo), 6), round(float(hi), 6)],
        n_boot=n_boot,
        seed=seed,
    )


def wilcoxon_paired(a, b):
    """Two-sided Wilcoxon signed-rank on per-line CER (a vs b). delta = a - b."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    d = x - y
    n = len(d)
    n_nonzero = int(np.sum(np.abs(d) > 1e-12))
    out = dict(n=n, n_nonzero=n_nonzero, mean_delta=round(float(d.mean()), 6))
    if n_nonzero == 0:
        out.update(p_wilcox=1.0, p_pratt=1.0, note="all paired differences are zero")
        return out
    for name, zero_method in (("p_wilcox", "wilcox"), ("p_pratt", "pratt")):
        try:
            res = wilcoxon(x, y, zero_method=zero_method, alternative="two-sided", method="auto")
            out[name] = float(res.pvalue)
            out[f"stat_{zero_method}"] = float(res.statistic)
        except ValueError as e:
            out[name] = None
            out[f"{name}_error"] = str(e)
    return out


def compare_methods(rows, cond, method_a, method_b):
    """Paired tests of method_a vs method_b (delta = CER_a - CER_b). Negative => a better."""
    a = [r[method_a]["cer"] for r in rows if r["cond"] == cond]
    b = [r[method_b]["cer"] for r in rows if r["cond"] == cond]
    assert len(a) == len(b) == 30, (cond, method_a, method_b, len(a), len(b))
    d = [aa - bb for aa, bb in zip(a, b)]
    w = wilcoxon_paired(a, b)
    boot = bootstrap_ci(d)
    bws = count_bws(a, b)
    return dict(
        cond=cond,
        method_a=method_a,
        method_b=method_b,
        n=len(a),
        mean_cer_a=mean(a),
        mean_cer_b=mean(b),
        mean_delta=round(sum(d) / len(d), 6),
        better_worse_same=bws,
        wilcoxon=w,
        bootstrap_mean_delta=boot,
    )


def match_prev(got, expected, places=4):
    if expected is None or got is None:
        return dict(expected=expected, got=got, match=False)
    return dict(expected=expected, got=got, match=round(got, places) == round(expected, places),
                abs_diff=round(abs(got - expected), 6))


def ocr_box(gray, box):
    t = time.perf_counter()
    hyp = ocr(crop(gray, box))
    return hyp, (time.perf_counter() - t) * 1000


def refine(method, box, H, gray, neighbors, params):
    t = time.perf_counter()
    out = METHODS[method](box, H, gray=gray, neighbors=neighbors, **params)
    return out, (time.perf_counter() - t) * 1000


def main():
    assert OUT.name == "rerun-20261112"
    for name in FORBIDDEN:
        p = CFG.out_dir / name
        assert p.exists(), f"expected existing out folder {p}"
    OUT.mkdir(parents=True, exist_ok=True)
    mem = {"start_MB": mb()}

    items = [it for it in load_items(CFG.datasets["thai-ocr-evaluation"]) if it.text.strip()]
    tune_ids = {it.id for it in items if split_of(it.id) == "tune"}
    test_ids = {it.id for it in items if split_of(it.id) == "test"}
    assert len(items) == 58 and len(tune_ids) == 28 and len(test_ids) == 30, (
        len(items), len(tune_ids), len(test_ids)
    )
    by_id = {it.id: it for it in items}

    print("building conditions (clean + tight from build_conditions)...", flush=True)
    conds = build_conditions(items)
    mem["after_conditions_MB"] = mb()

    # Warm up CRAFT (model load) and correction so timings exclude init.
    print("warming up CRAFT + PyThaiNLP...", flush=True)
    g0 = conds["clean"][0]["gray"]
    _ = det_craft(g0)
    _ = fix("ทดสอบ", "spell", 5)
    mem["after_warmup_MB"] = mb()

    # ---- OCR all requested methods on held-out (clean, tight) ----
    rows = []  # one row per test line per condition
    timing = {k: [] for k in (
        "craft", "proj", "adaptive_on_craft", "adaptive_on_proj",
        "symmetric_on_proj", "asymmetric_on_proj",
    )}

    for cname in ("clean", "tight"):
        t_cond = time.perf_counter()
        for pg in conds[cname]:
            test_lines = [l for l in pg["lines"] if l[0].id in test_ids]
            if not test_lines:
                continue
            g = pg["gray"]
            H, W = g.shape
            n_page = len(pg["lines"])

            t = time.perf_counter()
            bs_c = det_craft(g)
            craft_ms = (time.perf_counter() - t) * 1000 / n_page
            t = time.perf_counter()
            bs_p = det_proj(g)
            proj_ms = (time.perf_counter() - t) * 1000 / n_page

            boxes_c = {i.id: match(bs_c, full, H, W) for i, full, _ in pg["lines"]}
            boxes_p = {i.id: match(bs_p, full, H, W) for i, full, _ in pg["lines"]}

            for it, full, tight in test_lines:
                timing["craft"].append(craft_ms)
                timing["proj"].append(proj_ms)
                nbs_c = [v for k, v in boxes_c.items() if k != it.id and v]
                nbs_p = [v for k, v in boxes_p.items() if k != it.id and v]
                b_c = boxes_c[it.id] or (0, 0, W, H)
                b_p = boxes_p[it.id] or (0, 0, W, H)

                ba_c, ms_ac = refine("adaptive", b_c, H, g, nbs_c, {"alpha": ALPHA})
                ba_p, ms_ap = refine("adaptive", b_p, H, g, nbs_p, P_PROJ["adaptive"])
                bs_p_sym, ms_sym = refine("symmetric", b_p, H, g, nbs_p, P_PROJ["symmetric"])
                bs_p_asy, ms_asy = refine("asymmetric", b_p, H, g, nbs_p, P_PROJ["asymmetric"])
                timing["adaptive_on_craft"].append(ms_ac)
                timing["adaptive_on_proj"].append(ms_ap)
                timing["symmetric_on_proj"].append(ms_sym)
                timing["asymmetric_on_proj"].append(ms_asy)

                methods = {
                    "craft": b_c,
                    "craft_adaptive": ba_c,
                    "proj": b_p,
                    "proj_adaptive": ba_p,
                    "proj_symmetric": bs_p_sym,
                    "proj_asymmetric": bs_p_asy,
                }
                rec = dict(
                    cond=cname,
                    line_id=it.id,
                    category=it.category,
                    split="test",
                    gt=it.text,
                    img_hw=[int(H), int(W)],
                    full_box=list(map(int, full)),
                    tight_box=list(map(int, tight)),
                    craft_detected=boxes_c[it.id] is not None,
                    proj_detected=boxes_p[it.id] is not None,
                    craft_det_ms=round(craft_ms, 2),
                    proj_det_ms=round(proj_ms, 2),
                    page_n_lines=n_page,
                )
                for name, box in methods.items():
                    hyp, ocr_ms = ocr_box(g, box)
                    rec[name] = dict(
                        box=list(map(int, box)),
                        hyp=hyp,
                        cer=round(cer(hyp, it.text), 4),
                        wer=round(wer(hyp, it.text), 4),
                        ocr_ms=round(ocr_ms, 1),
                    )
                    if name == "craft_adaptive":
                        rec[name]["refine_ms"] = round(ms_ac, 3)
                    elif name == "proj_adaptive":
                        rec[name]["refine_ms"] = round(ms_ap, 3)
                    elif name == "proj_symmetric":
                        rec[name]["refine_ms"] = round(ms_sym, 3)
                    elif name == "proj_asymmetric":
                        rec[name]["refine_ms"] = round(ms_asy, 3)
                rows.append(rec)
        print(f"done test OCR {cname} in {time.perf_counter() - t_cond:.1f}s  n={sum(1 for r in rows if r['cond']==cname)}", flush=True)
    mem["after_test_ocr_MB"] = mb()

    # ---- tune-split grid for correction (clean, A=craft and B=proj+adaptive), not used on test to choose) ----
    print("OCR tune split (clean) for correction grid...", flush=True)
    tune_raw = []
    for pg in conds["clean"]:
        lines = [l for l in pg["lines"] if l[0].id in tune_ids]
        if not lines:
            continue
        g = pg["gray"]
        H, W = g.shape
        bs_c, bs_p = det_craft(g), det_proj(g)
        boxes_c = {i.id: match(bs_c, full, H, W) for i, full, _ in pg["lines"]}
        boxes_p = {i.id: match(bs_p, full, H, W) for i, full, _ in pg["lines"]}
        for it, full, _ in lines:
            b_c = boxes_c[it.id] or (0, 0, W, H)
            b_p = boxes_p[it.id] or (0, 0, W, H)
            nbs_p = [v for k, v in boxes_p.items() if k != it.id and v]
            b_pa, _ = refine("adaptive", b_p, H, g, nbs_p, {"alpha": ALPHA})
            hyp_c, _ = ocr_box(g, b_c)
            hyp_p, _ = ocr_box(g, b_pa)
            tune_raw.append(dict(line_id=it.id, pipeline="A", hyp=hyp_c, ref=it.text))
            tune_raw.append(dict(line_id=it.id, pipeline="B", hyp=hyp_p, ref=it.text))

    grid = []
    for mode, minlen in [("norm", 0)] + [("spell", k) for k in (2, 3, 4, 5)]:
        d = [cer(fix(r["hyp"], mode, minlen), r["ref"]) - cer(r["hyp"], r["ref"]) for r in tune_raw]
        grid.append(dict(mode=mode, minlen=minlen, tune_delta_cer=round(sum(d) / len(d), 4)))
    best = min(grid, key=lambda g: (g["tune_delta_cer"], g["mode"] != "norm", -g["minlen"]))
    print("tune grid", grid, "best", best, flush=True)

    # Apply normalize-only and normalize+spell to every method (cheap); highlight proposed later.
    for rec in rows:
        gt = rec["gt"]
        for name in ("craft", "craft_adaptive", "proj", "proj_adaptive", "proj_symmetric", "proj_asymmetric"):
            hyp = rec[name]["hyp"]
            t = time.perf_counter()
            hyp_n = fix(hyp, "norm", 0)
            rec[name]["norm_ms"] = round((time.perf_counter() - t) * 1000, 3)
            rec[name]["hyp_norm"] = hyp_n
            rec[name]["cer_norm"] = round(cer(hyp_n, gt), 4)
            rec[name]["wer_norm"] = round(wer(hyp_n, gt), 4)
            t = time.perf_counter()
            hyp_s = fix(hyp, best["mode"], best["minlen"])
            rec[name]["corr_ms"] = round((time.perf_counter() - t) * 1000, 3)
            rec[name]["hyp_corr"] = hyp_s
            rec[name]["cer_corr"] = round(cer(hyp_s, gt), 4)
            rec[name]["wer_corr"] = round(wer(hyp_s, gt), 4)
            rec[name]["text_changed_norm"] = "".join(hyp_n.split()) != "".join(hyp.split())
            rec[name]["text_changed_corr"] = "".join(hyp_s.split()) != "".join(hyp.split())
    mem["peak_MB"] = mb()

    METHODS_EVAL = [
        "craft", "craft_adaptive", "proj", "proj_adaptive",
        "proj_symmetric", "proj_asymmetric",
    ]
    by = {}
    for cname in ("clean", "tight"):
        sel = [r for r in rows if r["cond"] == cname]
        assert len(sel) == 30
        base = [r["craft"]["cer"] for r in sel]
        for name in METHODS_EVAL:
            by[f"{cname}|{name}"] = dict(
                n=30,
                cer=mean([r[name]["cer"] for r in sel]),
                wer=mean([r[name]["wer"] for r in sel]),
                cer_norm=mean([r[name]["cer_norm"] for r in sel]),
                wer_norm=mean([r[name]["wer_norm"] for r in sel]),
                cer_corr=mean([r[name]["cer_corr"] for r in sel]),
                wer_corr=mean([r[name]["wer_corr"] for r in sel]),
                vs_craft=count_bws([r[name]["cer"] for r in sel], base),
                changed_norm=sum(r[name]["text_changed_norm"] for r in sel),
                changed_corr=sum(r[name]["text_changed_corr"] for r in sel),
            )
        # correction vs raw on proposed pipeline
        for tag, raw_key, ckey in (
            ("proj_adaptive_norm_vs_raw", "cer", "cer_norm"),
            ("proj_adaptive_corr_vs_raw", "cer", "cer_corr"),
        ):
            raw = [r["proj_adaptive"][raw_key] for r in sel]
            nxt = [r["proj_adaptive"][ckey] for r in sel]
            by[f"{cname}|{tag}"] = count_bws(nxt, raw)
            by[f"{cname}|{tag}"]["changed_text"] = sum(
                r["proj_adaptive"]["text_changed_norm" if "norm" in tag else "text_changed_corr"]
                for r in sel
            )

    stats = [
        compare_methods(rows, "clean", "proj_adaptive", "craft"),
        compare_methods(rows, "tight", "proj_adaptive", "craft"),
        compare_methods(rows, "clean", "craft_adaptive", "craft"),
        compare_methods(rows, "tight", "craft_adaptive", "craft"),
    ]

    timing_med = {k: median(v) for k, v in timing.items()}
    timing_mean = {k: round(float(np.mean(v)), 2) if v else None for k, v in timing.items()}

    # Reproduction check against previously reported numbers
    repro = {}
    checks = [
        ("clean|craft|cer", by["clean|craft"]["cer"], PREV["clean|craft"]["cer"]),
        ("clean|craft|wer", by["clean|craft"]["wer"], PREV["clean|craft"]["wer"]),
        ("clean|craft_adaptive|cer", by["clean|craft_adaptive"]["cer"], PREV["clean|craft_adaptive"]["cer"]),
        ("clean|proj_adaptive|cer", by["clean|proj_adaptive"]["cer"], PREV["clean|proj_adaptive"]["cer"]),
        ("clean|proj_adaptive|wer", by["clean|proj_adaptive"]["wer"], PREV["clean|proj_adaptive"]["wer"]),
        ("tight|craft|cer", by["tight|craft"]["cer"], PREV["tight|craft"]["cer"]),
        ("tight|craft|wer", by["tight|craft"]["wer"], PREV["tight|craft"]["wer"]),
        ("tight|proj_adaptive|cer", by["tight|proj_adaptive"]["cer"], PREV["tight|proj_adaptive"]["cer"]),
        ("tight|proj_adaptive|wer", by["tight|proj_adaptive"]["wer"], PREV["tight|proj_adaptive"]["wer"]),
        ("tight|craft_adaptive|cer", by["tight|craft_adaptive"]["cer"], PREV["tight|craft_adaptive"]["cer"]),
    ]
    for k, got, exp in checks:
        repro[k] = match_prev(got, exp)
    bws = by["clean|craft_adaptive"]["vs_craft"]
    exp_bws = PREV["clean|craft_adaptive"]["better_worse_same"]
    repro["clean|craft_adaptive|better_worse_same"] = dict(
        expected=exp_bws,
        got=[bws["better"], bws["worse"], bws["same"]],
        match=[bws["better"], bws["worse"], bws["same"]] == exp_bws,
    )

    # CRAFT-fail candidate set (already computed; no GT, so no CER)
    fail_path = CFG.out_dir / "craft-fail-20261112" / "stats.json"
    fail_stats = json.loads(fail_path.read_text()) if fail_path.exists() else None

    protocol = dict(
        dataset="thai-ocr-evaluation (HF, 58 lines with non-empty GT)",
        split="sha256(f'{seed}:{line_id}') % 10000 < 5000 -> tune; seed=42; tune=28, test=30",
        conditions=["clean", "tight (3-line pages, 2px gap, same category, from craft_stress.build_conditions)"],
        detectors=dict(
            craft="easyocr.Reader(['th','en'], gpu=False, recognizer=False) detect text_threshold=0.7 low_text=0.4 link_threshold=0.4 width_ths=1.0; grayscale converted to BGR",
            proj="horizontal projection, frac=0.05, drop runs < 30% median height (det_proj)",
        ),
        refinement=dict(
            adaptive={"alpha": ALPHA},
            proj_symmetric=P_PROJ["symmetric"],
            proj_asymmetric=P_PROJ["asymmetric"],
            note="Params taken from the existing tune-split settings in craft_stress.py; not retuned.",
        ),
        ocr=dict(
            engine="tesseract",
            lang=CFG.lang,
            psm=CFG.psm,
            oem=CFG.oem,
            crop_border=CFG.crop_border,
            tesseract_cmd=CFG.tesseract_cmd,
            note="Existing tbr.ocr.ocr() uses CFG.lang='tha' (not tha+eng). Same wrapper as prior held-out runs.",
        ),
        wer="macro-average of per-line PyThaiNLP newmm WER (scripts/word_assembly.wer)",
        cer="macro-average of per-line NFC-whitespace-stripped CER (tbr.eval.cer)",
        correction=dict(
            method="pythainlp.util.normalize, then newmm tokens; Thai-only OOV tokens with len>=minlen go through pythainlp.spell.correct",
            tune_grid=grid,
            chosen=best,
        ),
        neighbors="clean pages are single-line (neighbors=[]); tight pages use other lines on the stacked page",
    )

    summary = dict(
        n_test=30,
        n_tune=28,
        n_dataset=58,
        protocol=protocol,
        by=by,
        tests=stats,
        timing_ms_per_line_median=timing_med,
        timing_ms_per_line_mean=timing_mean,
        memory_MB=mem,
        reproduction=repro,
        reproduction_all_match=all(v.get("match") is True for v in repro.values()),
        craft_fail_set=fail_stats,
        previous_reference=PREV,
        tesseract_lang=CFG.lang,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "per_line.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # Flat CSV for inspection
    flat = []
    for r in rows:
        base = {k: r[k] for k in (
            "cond", "line_id", "category", "gt", "craft_detected", "proj_detected",
            "craft_det_ms", "proj_det_ms",
        )}
        for name in METHODS_EVAL:
            m = r[name]
            flat.append(dict(
                **base, method=name, cer=m["cer"], wer=m["wer"],
                cer_norm=m["cer_norm"], wer_norm=m["wer_norm"],
                cer_corr=m["cer_corr"], wer_corr=m["wer_corr"],
                hyp=m["hyp"], hyp_norm=m["hyp_norm"], hyp_corr=m["hyp_corr"],
                box=" ".join(map(str, m["box"])),
                ocr_ms=m["ocr_ms"], refine_ms=m.get("refine_ms"),
            ))
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)

    # Save example crops / page snippets used later for figures
    ex_dir = OUT / "examples"
    ex_dir.mkdir(exist_ok=True)
    for rec in rows:
        if rec["line_id"] in ("pdf_enth_5", "real_5") and rec["cond"] in ("clean", "tight"):
            # locate the page gray
            for pg in conds[rec["cond"]]:
                ids = [l[0].id for l in pg["lines"]]
                if rec["line_id"] in ids:
                    cv2.imwrite(str(ex_dir / f"{rec['cond']}_{rec['line_id']}_page.png"), pg["gray"])
                    g = pg["gray"]
                    for name in METHODS_EVAL:
                        box = rec[name]["box"]
                        cv2.imwrite(str(ex_dir / f"{rec['cond']}_{rec['line_id']}_{name}.png"), crop(g, box))
                    cv2.imwrite(str(ex_dir / f"{rec['cond']}_{rec['line_id']}_fullbox.png"), crop(g, rec["full_box"]))
                    break

    print(json.dumps(dict(
        by=by,
        timing_median=timing_med,
        memory_MB=mem,
        reproduction_all_match=summary["reproduction_all_match"],
        tests=[{k: t[k] for k in ("cond", "method_a", "method_b", "mean_delta", "better_worse_same") if k in t}
               | {"p_wilcox": t["wilcoxon"].get("p_wilcox"), "ci95": t["bootstrap_mean_delta"]["ci95"]}
               for t in stats],
    ), ensure_ascii=False, indent=2))
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
