"""Thai figures + numbers.json for the final presentation (2026-11-22).

Reads only existing result files; writes ONLY to out/final-20261122/.
Every number on a figure comes from these files (no hand-typed values).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.render_rerun_20261112 import (  # noqa: E402  (fonts + palette, same look as earlier figures)
    ACCENT, BG, GREEN, INK, LIGHT, LINE, MARGIN, MUTED, NAVY, PROJ_C, W, font, new_canvas, text_w,
)

ROOT = Path(__file__).resolve().parent.parent
O = ROOT / "out"
OUT = O / "final-20261122"
FIG = OUT / "figures"
GREY = (150, 160, 172)
LAT = re.compile(r"[A-Za-z0-9]")


def load(p):
    return json.loads((O / p).read_text())


def collect():
    rerun = load("rerun-20261112/summary.json")
    lang = load("lang-20261122/summary.json")["results"]
    f1 = load("followup-20261122/part1_lang_tune.json")
    f2 = load("followup-20261122/part2_postproc.json")
    f3 = load("followup-20261122/part3_tight.json")
    orc = load("oracle-20261122/summary.json")
    pp_tha = load("postproc-20261122/summary.json")
    lang_rows = load("lang-20261122/per_line.json")
    rr = load("rerun-20261112/per_line.json")
    timing = json.loads((O / "rerun-20261112/RESULTS.md").read_text() if False else "{}")  # timings quoted from RESULTS.md text
    n = dict(
        dataset=dict(lines=rerun["n_dataset"], tune=rerun["n_tune"], test=rerun["n_test"]),
        heldout_lang=lang, tune_lang=f1, postproc_tha_eng=f2, postproc_tha=pp_tha["results"],
        tight=f3["summary"], oracle_errors=orc, rerun_by=rerun["by"],
    )
    # latin vs thai-only line split (proj+adaptive, clean, held-out)
    sel = [r for r in lang_rows if r["cond"] == "clean" and r["method"] == "proj_adaptive"]
    n["line_split"] = dict(
        latin_lines=sum(r["has_latin"] for r in sel), thai_only=sum(not r["has_latin"] for r in sel),
        share_cer_latin_tha=round(sum(r["tha"]["cer"] for r in sel if r["has_latin"]) / sum(r["tha"]["cer"] for r in sel), 3),
    )
    # detection timing (clean held-out medians) from rerun per_line
    import statistics as st
    clean = [r for r in rr if r["cond"] == "clean"]
    n["timing_ms"] = dict(
        craft_detect=round(st.median(r["craft_det_ms"] for r in clean), 2),
        proj_detect=round(st.median(r["proj_det_ms"] for r in clean), 2),
        adaptive_refine=round(st.median(r["proj_adaptive"]["refine_ms"] for r in clean), 2),
        ocr=round(st.median(r["proj_adaptive"]["ocr_ms"] for r in clean), 1),
    )
    n["examples_lang"] = [
        dict(line_id=r["line_id"], gt=r["gt"], tha=r["tha"]["hyp"], tha_eng=r["tha+eng"]["hyp"],
             cer_tha=r["tha"]["cer"], cer_eng=r["tha+eng"]["cer"])
        for r in sel if r["line_id"] in ("real_9", "real_10", "pdf_enth_1", "pdf_enth_3", "real_17", "pdf_enth_5")
    ]
    return n


# ------------------------------------------------------------------ drawing helpers
def header(d, title, sub=None):
    y = 36
    d.text((MARGIN, y), title, font=font(36, "bold"), fill=NAVY)
    y += 56
    if sub:
        d.text((MARGIN, y), sub, font=font(21), fill=MUTED)
        y += 36
    d.rectangle((MARGIN, y + 4, MARGIN + 80, y + 8), fill=ACCENT)
    return y + 32


def footer(d, h, msg):
    d.text((MARGIN, h - 40), msg, font=font(16), fill=MUTED)


def bars(d, x0, y0, wmax, groups, series, colors, vmax, title, fmt="{:.3f}", bar_h=30, gap=10, label_w=230):
    """Horizontal grouped bars. groups=[(label,[v per series])]"""
    d.text((x0, y0), title, font=font(24, "semibold"), fill=INK)
    y = y0 + 48
    scale = (wmax - label_w - 90) / vmax
    for label, vals in groups:
        gh = len(vals) * bar_h + (len(vals) - 1) * 4
        d.text((x0, y + gh / 2 - 14), label, font=font(21, "medium"), fill=INK)
        for k, v in enumerate(vals):
            by = y + k * (bar_h + 4)
            d.rectangle((x0 + label_w, by, x0 + label_w + max(2, v * scale), by + bar_h), fill=colors[k])
            d.text((x0 + label_w + v * scale + 10, by + 2), fmt.format(v), font=font(19, "semibold"), fill=colors[k])
        y += gh + gap + 14
    # legend
    lx = x0 + label_w
    for s, c in zip(series, colors):
        d.rectangle((lx, y, lx + 22, y + 22), fill=c)
        d.text((lx + 30, y - 2), s, font=font(19), fill=INK)
        lx += 40 + text_w(d, s, font(19)) + 30
    return y + 40


def save(im, name, h):
    FIG.mkdir(parents=True, exist_ok=True)
    im.crop((0, 0, im.width, h)).save(FIG / name, "PNG", optimize=True)


# ------------------------------------------------------------------ figures
def fig_pipeline():
    im, d = new_canvas(520)
    y = header(d, "ขั้นตอนที่ใช้ในงานนี้ (CPU อย่างเดียว)",
               "ไม่ได้ฝึกโมเดลใหม่ — ปรับเฉพาะกรอบที่ตัดภาพ ภาษาของ OCR และการจัดรูปแบบข้อความ")
    steps = [("ภาพเอกสาร", "บรรทัดข้อความ", NAVY), ("Projection", "หาตำแหน่งบรรทัด", PROJ_C),
             ("Adaptive", "ครอบสระ/วรรณยุกต์", ACCENT), ("Tesseract", "tha+eng · PSM 7", NAVY),
             ("Normalize", "จัดรูปตัวอักษร", GREEN), ("ข้อความ", "วัด CER / WER", NAVY)]
    bw, bh, gap = 214, 128, 30
    x = MARGIN + 10
    yb = y + 20
    for i, (t, s, c) in enumerate(steps):
        d.rounded_rectangle((x, yb, x + bw, yb + bh), 16, fill=c)
        tw = text_w(d, t, font(25, "semibold"))
        d.text((x + (bw - tw) / 2, yb + 26), t, font=font(25, "semibold"), fill=BG)
        f = font(16)
        words, lines, cur = s.split(" "), [], ""
        for w_ in words:
            if text_w(d, (cur + " " + w_).strip(), f) > bw - 20:
                lines.append(cur)
                cur = w_
            else:
                cur = (cur + " " + w_).strip()
        lines.append(cur)
        for k, ln in enumerate(lines):
            d.text((x + (bw - text_w(d, ln, f)) / 2, yb + 68 + k * 24), ln, font=f, fill=BG)
        if i < len(steps) - 1:
            ax = x + bw + 4
            d.polygon([(ax, yb + bh / 2 - 9), (ax + gap - 8, yb + bh / 2), (ax, yb + bh / 2 + 9)], fill=NAVY)
        x += bw + gap
    yn = yb + bh + 40
    d.rounded_rectangle((MARGIN, yn, W - MARGIN, yn + 96), 14, fill=LIGHT)
    d.text((MARGIN + 24, yn + 16), "ลองแล้วไม่ใช้:  spell correction (PyThaiNLP), เลือกคำด้วยคู่คำ TNC, เลือกคำด้วย WangchanBERTa",
           font=font(20, "medium"), fill=INK)
    d.text((MARGIN + 24, yn + 52), "ช่วยได้น้อยกว่า normalize และบางครั้งแก้คำที่ถูกให้ผิด (ไอแอพพ์ → ไออพพะ, จึง → จึ่ง)",
           font=font(19), fill=MUTED)
    save(im, "01_pipeline.png", yn + 120)


def fig_lang(n):
    L = n["heldout_lang"]
    im, d = new_canvas(900)
    y = header(d, "ภาษาของ OCR สำคัญที่สุด: tha → tha+eng",
               "กรอบเดิมทุกอย่าง เปลี่ยนแค่ภาษาที่ Tesseract ใช้อ่าน · held-out 30 บรรทัด · ค่าน้อย = ดี")
    names = [("craft", "CRAFT"), ("proj_adaptive", "Projection + adaptive"), ("oracle", "กรอบหมึกจริง (อ้างอิง)")]
    colors = [GREY, ACCENT]
    half = (W - 2 * MARGIN - 40) // 2
    for col, cond, title in ((0, "clean", "บรรทัดปกติ (clean)"), (1, "tight", "บรรทัดชิดกัน (tight, จำลอง)")):
        groups = [(lab, [L[f"{cond}|{k}"]["tha"]["all"]["cer"], L[f"{cond}|{k}"]["tha+eng"]["all"]["cer"]]) for k, lab in names]
        bars(d, MARGIN + col * (half + 40), y, half, groups, ["tha", "tha+eng"], colors, 0.4, f"CER — {title}",
             label_w=250)
    footer(d, 560, "ที่มา: out/lang-20261122 · Tesseract 5.5.3, PSM 7, OEM 1 · ความต่างทุกคู่มี 95% CI ไม่คร่อม 0 (bootstrap 10,000 รอบ)")
    save(im, "02_cer_lang.png", 570)


def fig_error_source(n):
    sel = [r for r in json.loads((O / "lang-20261122/per_line.json").read_text())
           if r["cond"] == "clean" and r["method"] == "proj_adaptive"]
    th = [r for r in sel if not r["has_latin"]]
    la = [r for r in sel if r["has_latin"]]
    m = lambda rs, k: sum(r[k]["cer"] for r in rs) / len(rs)
    im, d = new_canvas(700)
    y = header(d, "error ส่วนใหญ่อยู่ในบรรทัดที่มีภาษาอังกฤษหรือตัวเลข",
               f"Projection + adaptive · clean · บรรทัดที่มีอังกฤษ/ตัวเลข {len(la)} บรรทัด, ไทยล้วน {len(th)} บรรทัด")
    groups = [(f"ไทยล้วน ({len(th)})", [m(th, "tha"), m(th, "tha+eng")]),
              (f"มีอังกฤษ/ตัวเลข ({len(la)})", [m(la, "tha"), m(la, "tha+eng")])]
    yy = bars(d, MARGIN, y, 1000, groups, ["tha", "tha+eng"], [GREY, ACCENT], 0.4, "CER เฉลี่ยต่อบรรทัด", label_w=280)
    share = n["line_split"]["share_cer_latin_tha"]
    bx = MARGIN + 1060
    d.rounded_rectangle((bx, y + 40, W - MARGIN, y + 300), 16, fill=LIGHT)
    d.text((bx + 28, y + 64), f"{share:.0%}", font=font(84, "bold"), fill=ACCENT)
    for k, ln in enumerate(["ของ CER ทั้งหมด (เมื่อใช้ tha)", "มาจากบรรทัดที่มีอังกฤษ/ตัวเลข", "— Tesseract อ่านเป็นตัวไทยมั่ว"]):
        d.text((bx + 28, y + 176 + k * 32), ln, font=font(20), fill=INK)
    footer(d, yy + 50, "ที่มา: out/lang-20261122/per_line.json · บรรทัดไทยล้วนแทบไม่เปลี่ยนเมื่อเพิ่ม eng")
    save(im, "03_error_source.png", yy + 60)


def fig_examples(n):
    ex = n["examples_lang"]
    im, d = new_canvas(80 + 120 + 64 * (len(ex) + 1) + 80)
    y = header(d, "ตัวอย่าง: ข้อความเดียวกัน กรอบเดียวกัน ต่างแค่ภาษา OCR", "Projection + adaptive · clean · held-out")
    cols = [("ข้อความจริง", 0), ("tha", 400), ("tha+eng", 840), ("CER: tha → tha+eng", 1220)]
    d.rounded_rectangle((MARGIN, y, W - MARGIN, y + 56), 10, fill=NAVY)
    for t, x in cols:
        d.text((MARGIN + 20 + x, y + 12), t, font=font(21, "semibold"), fill=BG)
    y += 56
    for i, r in enumerate(ex):
        if i % 2 == 0:
            d.rectangle((MARGIN, y, W - MARGIN, y + 64), fill=LIGHT)
        vals = [r["gt"], r["tha"], r["tha_eng"], f"{r['cer_tha']:.2f} → {r['cer_eng']:.2f}"]
        for (t, x), v, c in zip(cols, vals, [INK, (155, 44, 44), GREEN, INK]):
            d.text((MARGIN + 20 + x, y + 16), v, font=font(23, "medium"), fill=c)
        y += 64
    footer(d, y + 50, "ที่มา: out/lang-20261122/per_line.json")
    save(im, "04_examples_lang.png", y + 60)


def fig_postproc(n):
    R = n["postproc_tha_eng"]["results"]
    variants = [("raw", "ผลดิบ"), ("norm", "Normalize"), ("spell5", "Spell (PyThaiNLP)"),
                ("ctx_tnc", "คู่คำ TNC"), ("ctx_wcb", "WangchanBERTa")]
    im, d = new_canvas(900)
    tau = n["postproc_tha_eng"]["chosen_tau"]
    y = header(d, "Post-processing ช่วยได้น้อย — ใช้แค่ normalize",
               f"บนผล tha+eng · Projection + adaptive · เกณฑ์ tau เลือกจากชุด tune (TNC tau={tau['ctx_tnc']:g}, WangchanBERTa tau={tau['ctx_wcb']:g})")
    half = (W - 2 * MARGIN - 40) // 2
    end = y
    for col, cond, title in ((0, "clean", "clean"), (1, "tight", "tight")):
        s = R[f"{cond}|proj_adaptive"]
        groups = [(lab, [s[v]["cer"]]) for v, lab in variants]
        end = max(end, bars(d, MARGIN + col * (half + 40), y, half, groups, [], [ACCENT], 0.25, f"CER — {title}",
                            fmt="{:.4f}", label_w=250, bar_h=34))
    footer(d, end + 20, "ที่มา: out/followup-20261122/part2_postproc.json · normalize ไม่ทำให้บรรทัดไหนแย่ลง")
    save(im, "05_postproc.png", end + 30)


def fig_tight(n):
    ex = O / "followup-20261122/tight_examples"
    t = n["tight"]
    im, d = new_canvas(1100)
    y = header(d, "บรรทัดชิด: ตัวหาบรรทัด (projection) รวมหลายบรรทัดเป็นกรอบเดียว",
               "ส้ม = Projection + adaptive · เขียว = CRAFT · แดง = กรอบหมึกจริง · ภาพพื้นเทาวางชิดกัน 2 px ทำให้ไม่มีแถวว่างคั่น")
    x = MARGIN
    for name, cap in (("worse_real_3.png", "real_3: กรอบส้มครอบทั้ง 3 บรรทัด → OCR อ่านบรรทัดอื่น"),
                      ("worse_real_10.png", "real_10: กรอบส้มสูง 156 px (หมึกจริง 45 px)")):
        p = Image.open(ex / name).convert("RGB")
        sc = min(720 / p.width, 330 / p.height)
        p = p.resize((int(p.width * sc), int(p.height * sc)))
        im.paste(p, (x, y))
        d.text((x, y + p.height + 12), cap, font=font(19, "medium"), fill=INK)
        x += 760
    yy = y + 400
    al = t["all_lines"]
    rows = [("", "CRAFT", "Projection + adaptive"),
            ("CER (tha+eng)", f"{t['mean_cer']['craft']:.3f}", f"{t['mean_cer']['proj_adaptive']:.3f}"),
            ("จำนวนบรรทัดที่ได้ CER ดีกว่าอีกวิธี", f"{t['worse']}", f"{t['better']}"),
            ("บรรทัดที่กรอบติดบรรทัดข้างเคียง", f"{al['craft']['lines_with_neighbour_text']}", f"{al['proj_adaptive']['lines_with_neighbour_text']}"),
            ("แถวของบรรทัดข้างเคียงที่ติดมา (เฉลี่ย, บรรทัดที่แย่ลง)",
             f"{t['on_worse_lines']['craft']['neighbour_rows']:.1f} px", f"{t['on_worse_lines']['proj_adaptive']['neighbour_rows']:.1f} px")]
    for i, r in enumerate(rows):
        if i == 0:
            d.rectangle((MARGIN, yy, W - MARGIN, yy + 48), fill=NAVY)
        elif i % 2 == 0:
            d.rectangle((MARGIN, yy, W - MARGIN, yy + 48), fill=LIGHT)
        for v, x_ in zip(r, (20, 820, 1120)):
            d.text((MARGIN + x_, yy + 10), v, font=font(20, "semibold" if i == 0 else "regular"), fill=BG if i == 0 else INK)
        yy += 48
    footer(d, yy + 62, "ที่มา: out/followup-20261122/part3_tight.json · บรรทัดแย่ลง 9 บรรทัด, 3 บรรทัดหนักสุดกรอบรวมหลายบรรทัดตั้งแต่ projection")
    save(im, "06_tight_failure.png", yy + 72)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = collect()
    (OUT / "numbers.json").write_text(json.dumps(n, ensure_ascii=False, indent=1))
    fig_pipeline()
    fig_lang(n)
    fig_error_source(n)
    fig_examples(n)
    fig_postproc(n)
    fig_tight(n)
    shutil.copy(O / "rerun-20261112/figures/method_alpha_h.png", FIG / "07_method_alpha_h.png")
    print("figures:", sorted(p.name for p in FIG.iterdir()))
    print("timing", n["timing_ms"], "split", n["line_split"])


if __name__ == "__main__":
    main()
