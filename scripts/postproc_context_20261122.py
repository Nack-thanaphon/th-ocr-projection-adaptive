"""Context-aware post-OCR correction experiment (2026-11-22).

Writes ONLY to out/postproc-20261122/. Reuses the held-out split, detectors, refinement
and OCR wrapper of the 2026-11-12 rerun; changes no existing source or result file.

Question: OCR errors left after cropping are mostly real-word or near-word misreads
(e.g. "ความเสียง" for "ความเสี่ยง"). Plain spell correction (pythainlp.spell) only fixes
out-of-vocabulary words and also "fixes" proper nouns. Does a correction that looks at
neighbouring words do better?

Variants (all start from pythainlp.util.normalize):
  raw            OCR output as is
  norm           normalize only (best so far in rerun-20261112)
  spell5         normalize + pythainlp.spell for OOV Thai tokens len>=5 (rerun-20261112 setting)
  ctx_tnc        normalize + candidate edits scored by a TNC word-bigram LM, accept if gain > tau
  ctx_wcb        same candidates scored by WangchanBERTa pseudo-log-likelihood (mean per token)

Candidates per Thai token: one edit among upper/lower vowels and tone marks (insert / delete /
replace a tone mark, swap ิ/ี ึ/ื ุ/ู) plus pythainlp.spell suggestions for OOV tokens,
kept only if the result is a dictionary word. Tokens with Latin letters or digits are never
touched. tau is chosen on the TUNE split only (clean + tight, CRAFT and proj+adaptive), then
applied unchanged to the 30 held-out lines.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pythainlp.corpus import tnc
from pythainlp.corpus.common import thai_words
from pythainlp.spell import spell
from pythainlp.tokenize import Trie, word_tokenize
from pythainlp.util import normalize

from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.eval.cer import cer
from tbr.methods import METHODS
from tbr.ocr import ocr
from run_experiment import crop
from scripts.craft_stress import build_conditions, det_craft, det_proj, match
from scripts.rerun_heldout_v2 import split_of
from scripts.word_assembly import wer

OUT = CFG.out_dir / "postproc-20261122"
RERUN = CFG.out_dir / "rerun-20261112" / "per_line.json"
ORACLE = CFG.out_dir / "oracle-20261122" / "oracle_per_line.json"
ALPHA = 0.3
TAUS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
N_BOOT, BOOT_SEED = 10000, 20261122

THAI_ONLY = re.compile(r"^[฀-๿]+$")
CONS = set("กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ")
TONES = ["่", "้", "๊", "๋"]  # ่ ้ ๊ ๋
UPLOW = set("ัิีึืุู็")  # marks a tone may follow
SWAPS = {"ิ": "ี", "ี": "ิ", "ึ": "ื", "ื": "ึ",
         "ุ": "ู", "ู": "ุ"}

DICT = set(thai_words())


# ---------------------------------------------------------------- language models
class TncBigram:
    """Interpolated word-bigram LM over the Thai National Corpus (pythainlp.corpus.tnc)."""

    def __init__(self, lam=0.7):
        self.uni = tnc.unigram_word_freqs()
        self.bi = tnc.bigram_word_freqs()
        self.N = sum(self.uni.values())
        self.V = len(self.uni)
        self.lam = lam
        # segment with TNC's own vocabulary only: a general dictionary adds compounds
        # (e.g. ความเสี่ยง, ต่ำกว่า) that TNC never counts, which would penalise the right word
        self.trie = Trie({w for w in self.uni if THAI_ONLY.match(w)})

    def p_uni(self, w):
        c = self.uni.get(w, 0)
        if c == 0 and not THAI_ONLY.match(w):
            return 1e-6  # Latin / digits: neutral-ish, never edited anyway
        return (c + 0.1) / (self.N + 0.1 * self.V)

    def tokens(self, s):
        return [t for t in word_tokenize(s, custom_dict=self.trie, engine="newmm") if t.strip()]

    def score(self, s):
        toks = ["<s/>"] + self.tokens(s) + ["<s/>"]
        lp = 0.0
        for a, b in zip(toks, toks[1:]):
            ca = self.uni.get(a, 0) if a != "<s/>" else 480202
            pb = self.lam * (self.bi.get((a, b), 0) / ca if ca else 0.0) + (1 - self.lam) * self.p_uni(b)
            lp += math.log(pb)
        return lp


class WangchanPLL:
    """Mean pseudo-log-likelihood per subword under WangchanBERTa (masked LM)."""

    def __init__(self):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        name = "airesearch/wangchanberta-base-att-spm-uncased"
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForMaskedLM.from_pretrained(name).eval()

    @lru_cache(maxsize=200000)
    def score(self, s):
        torch = self.torch
        ids = self.tok(s.replace(" ", "<_>"), return_tensors="pt")["input_ids"][0]
        n = len(ids) - 2
        if n <= 0:
            return 0.0
        b = ids.repeat(n, 1)
        for i in range(n):
            b[i, i + 1] = self.tok.mask_token_id
        with torch.no_grad():
            lp = torch.log_softmax(self.model(b).logits, -1)
        return sum(lp[i, i + 1, ids[i + 1]].item() for i in range(n)) / n


# ---------------------------------------------------------------- candidates
def mark_edits(w):
    out = set()
    for i, ch in enumerate(w):
        if ch in TONES:
            out.add(w[:i] + w[i + 1:])
            for t in TONES:
                if t != ch:
                    out.add(w[:i] + t + w[i + 1:])
        if ch in SWAPS:
            out.add(w[:i] + SWAPS[ch] + w[i + 1:])
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if (ch in CONS or ch in UPLOW) and nxt not in TONES and nxt not in UPLOW:
            for t in TONES:
                out.add(w[:i + 1] + t + w[i + 1:])
    out.discard(w)
    return out


@lru_cache(maxsize=100000)
def candidates(w):
    if not THAI_ONLY.match(w):
        return ()
    cs = {c for c in mark_edits(w) if c in DICT}
    if w not in DICT and len(w) >= 2:
        cs |= {c for c in spell(w)[:3] if c != w and THAI_ONLY.match(c)}
    return tuple(sorted(cs))


def spell5(text):
    t = " ".join(normalize(text).split())
    out = []
    for w in word_tokenize(t, engine="newmm", keep_whitespace=True):
        if THAI_ONLY.match(w) and len(w) >= 5 and w not in DICT:
            sug = spell(w)
            w = sug[0] if sug else w
        out.append(w)
    return "".join(out)


def ctx_correct(text, lm, tau, max_passes=3):
    """Greedy: apply the single-token edit with the largest LM gain while gain > tau."""
    s = " ".join(normalize(text).split())
    changes = []
    for _ in range(max_passes):
        toks = word_tokenize(s, engine="newmm", keep_whitespace=True)
        base = lm.score(s)
        best = None
        for i, w in enumerate(toks):
            for c in candidates(w):
                cand = "".join(toks[:i] + [c] + toks[i + 1:])
                gain = lm.score(cand) - base
                if best is None or gain > best[0]:
                    best = (gain, cand, w, c)
        if best is None or best[0] <= tau:
            break
        changes.append(dict(frm=best[2], to=best[3], gain=round(best[0], 3)))
        s = best[1]
    return s, changes


def ctx_proposals(text, lm, max_passes=3):
    """Run greedy once with tau=-inf, recording the gain at each step, so any tau can be replayed."""
    s = " ".join(normalize(text).split())
    steps = []
    for _ in range(max_passes):
        toks = word_tokenize(s, engine="newmm", keep_whitespace=True)
        base = lm.score(s)
        best = None
        for i, w in enumerate(toks):
            for c in candidates(w):
                cand = "".join(toks[:i] + [c] + toks[i + 1:])
                gain = lm.score(cand) - base
                if best is None or gain > best[0]:
                    best = (gain, cand, w, c)
        if best is None:
            break
        steps.append(dict(gain=best[0], text=best[1], frm=best[2], to=best[3]))
        s = best[1]
    return " ".join(normalize(text).split()), steps


def replay(start, steps, tau):
    s, changes = start, []
    for st in steps:
        if st["gain"] <= tau:
            break
        s = st["text"]
        changes.append(dict(frm=st["frm"], to=st["to"], gain=round(st["gain"], 3)))
    return s, changes


# ---------------------------------------------------------------- data
def tune_hyps(items, tune_ids):
    """OCR the TUNE lines with CRAFT and proj+adaptive, clean + tight (same settings as the rerun)."""
    cache = OUT / "tune_hyps.json"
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
            for it, _full, _tight in lines:
                b_c = bc[it.id] or (0, 0, W, H)
                b_p = bp[it.id] or (0, 0, W, H)
                nbs = [v for k, v in bp.items() if k != it.id and v]
                b_pa = METHODS["adaptive"](b_p, H, gray=g, neighbors=nbs, alpha=ALPHA)
                for name, box in (("craft", b_c), ("proj_adaptive", b_pa)):
                    rows.append(dict(cond=cname, line_id=it.id, method=name, gt=it.text, hyp=ocr(crop(g, box))))
        print(f"tune OCR done: {cname} ({sum(r['cond'] == cname for r in rows)} rows)", flush=True)
    cache.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    return rows


def test_rows():
    per = json.loads(RERUN.read_text())
    orc = {(o["cond"], o["line_id"]): o for o in json.loads(ORACLE.read_text())}
    rows = []
    for r in per:
        for m in ("craft", "proj_adaptive"):
            rows.append(dict(cond=r["cond"], line_id=r["line_id"], method=m, gt=r["gt"], hyp=r[m]["hyp"]))
        rows.append(dict(cond=r["cond"], line_id=r["line_id"], method="oracle", gt=r["gt"],
                         hyp=orc[(r["cond"], r["line_id"])]["hyp"]))
    return rows


def bootstrap(deltas):
    rng = random.Random(BOOT_SEED)
    n = len(deltas)
    ms = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return round(ms[int(0.025 * N_BOOT)], 4), round(ms[int(0.975 * N_BOOT) - 1], 4)


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = [it for it in load_items(CFG.datasets["thai-ocr-evaluation"]) if it.text.strip()]
    tune_ids = {it.id for it in items if split_of(it.id) == "tune"}
    test_ids = {it.id for it in items if split_of(it.id) == "test"}
    assert len(tune_ids) == 28 and len(test_ids) == 30

    t0 = time.time()
    tune = tune_hyps(items, tune_ids)
    test = test_rows()
    print(f"rows: tune={len(tune)} test={len(test)}  ({time.time() - t0:.0f}s)", flush=True)

    lms = {"ctx_tnc": TncBigram()}
    print("TNC LM ready", flush=True)
    try:
        lms["ctx_wcb"] = WangchanPLL()
        print("WangchanBERTa ready", flush=True)
    except Exception as e:  # report, do not hide
        print("WangchanBERTa unavailable:", e, flush=True)

    # proposals once per (lm, row) -> any tau replayed for free
    for name, lm in lms.items():
        t = time.time()
        for r in tune + test:
            r.setdefault("prop", {})[name] = ctx_proposals(r["hyp"], lm)
        print(f"{name}: proposals for {len(tune) + len(test)} rows in {time.time() - t:.0f}s", flush=True)

    # tune tau on TUNE rows only: minimise mean CER after correction
    chosen, grids = {}, {}
    for name in lms:
        grid = []
        for tau in TAUS:
            d = [cer(replay(*r["prop"][name], tau)[0], r["gt"]) - cer(r["hyp"], r["gt"]) for r in tune]
            grid.append(dict(tau=tau, tune_delta_cer=round(sum(d) / len(d), 4)))
        best = min(grid, key=lambda g: (g["tune_delta_cer"], -g["tau"]))
        chosen[name], grids[name] = best["tau"], grid
        print(f"{name} tune grid {grid} -> tau={best['tau']}", flush=True)

    # apply to held-out
    variants = ["raw", "norm", "spell5"] + list(lms)
    per_line, changes_log = [], []
    for r in test:
        out = {"raw": r["hyp"], "norm": " ".join(normalize(r["hyp"]).split()), "spell5": spell5(r["hyp"])}
        for name in lms:
            s, ch = replay(*r["prop"][name], chosen[name])
            out[name] = s
            for c in ch:
                changes_log.append(dict(cond=r["cond"], line_id=r["line_id"], method=r["method"], variant=name,
                                        gt=r["gt"], **c))
        rec = dict(cond=r["cond"], line_id=r["line_id"], method=r["method"], gt=r["gt"])
        for v in variants:
            rec[v] = dict(hyp=out[v], cer=round(cer(out[v], r["gt"]), 4), wer=round(wer(out[v], r["gt"]), 4))
        per_line.append(rec)

    summary = {}
    for cond in ("clean", "tight"):
        for m in ("craft", "proj_adaptive", "oracle"):
            rs = [p for p in per_line if p["cond"] == cond and p["method"] == m]
            s = {"n": len(rs)}
            for v in variants:
                d = [p[v]["cer"] - p["raw"]["cer"] for p in rs]
                s[v] = dict(
                    cer=round(sum(p[v]["cer"] for p in rs) / len(rs), 4),
                    wer=round(sum(p[v]["wer"] for p in rs) / len(rs), 4),
                    better=sum(x < -1e-9 for x in d), worse=sum(x > 1e-9 for x in d),
                    changed=sum(p[v]["hyp"] != p["raw"]["hyp"] for p in rs),
                    delta_cer_ci95=bootstrap(d) if v != "raw" else None,
                )
            summary[f"{cond}|{m}"] = s

    (OUT / "summary.json").write_text(json.dumps(dict(
        protocol=dict(tune_n=28, test_n=30, taus=TAUS, chosen_tau=chosen, tune_grids=grids,
                      tnc="pythainlp tnc unigram+bigram, interpolated lam=0.7",
                      wangchanberta="airesearch/wangchanberta-base-att-spm-uncased, mean PLL per subword",
                      candidates="one tone-mark / vowel edit -> dictionary word, + top-3 pythainlp.spell for OOV",
                      untouched="tokens with Latin letters or digits"),
        results=summary), ensure_ascii=False, indent=1))
    (OUT / "per_line.json").write_text(json.dumps(per_line, ensure_ascii=False, indent=1))
    (OUT / "changes.json").write_text(json.dumps(changes_log, ensure_ascii=False, indent=1))

    print(f"\n{'cond|method':22} " + " ".join(f"{v:>16}" for v in variants))
    for k, s in summary.items():
        print(f"{k:22} " + " ".join(f"{s[v]['cer']:.4f} {s[v]['better']:>2}/{s[v]['worse']:<2}    " for v in variants))
    print(f"\nchanges on held-out ({len(changes_log)}):")
    for c in changes_log:
        print(f"  {c['variant']:8} {c['cond']:5} {c['method']:13} {c['line_id']:12} {c['frm']} -> {c['to']}  (gain {c['gain']})  GT: {c['gt']}")


if __name__ == "__main__":
    main()
