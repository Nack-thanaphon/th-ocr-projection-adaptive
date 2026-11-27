"""PDF report: CRAFT box vs CRAFT+adaptive (alpha=0.3) on the 30 held-out lines (seed 42), clean images.
Boxes come from out/craft-stress-20261111/results.csv (cond=clean, det=craft); Tesseract is re-run on
the same crops to get the text. HTML -> Chrome headless -> PDF.
Usage: .venv/bin/python scripts/craft_vs_adaptive_pdf.py"""
import base64, csv, html, subprocess, sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tbr.config import CFG
from tbr.dataio.boxes import load_items
from tbr.eval.cer import cer
from tbr.ocr import ocr
from run_experiment import crop

O = CFG.out_dir / "craft-stress-20261111"
BLUE, GREEN, RED = (227, 90, 52), (35, 132, 35), (63, 63, 195)   # BGR of #345ae3 #238443 #c33f3f
SRC = {"document": "PDF (ภาษาไทย)", "document_enth": "PDF (ไทย+อังกฤษ)", "real_document": "เอกสารสแกน/ภาพถ่ายจริง"}
rows = list(csv.DictReader(open(O / "results.csv", encoding="utf-8")))
box = {(r["line_id"], r["method"]): list(map(int, r["box"].strip("[]").split(",")))
       for r in rows if r["cond"] == "clean" and r["det"] == "craft" and r["split"] == "test"
       and r["method"] in ("none", "adaptive")}
items = {it.id: it for it in load_items(CFG.datasets["thai-ocr-evaluation"])}
ids = sorted({k[0] for k in box})
assert len(ids) == 30, len(ids)

def b64(img): return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()

recs = []
for i in ids:
    it = items[i]; g = cv2.imread(str(it.image), cv2.IMREAD_GRAYSCALE)
    out = {}
    for m in ("none", "adaptive"):
        c = crop(g, box[(i, m)]); hyp = ocr(c); out[m] = (c, hyp, cer(hyp, it.text))
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); s = max(1, round(600 / g.shape[1])) if g.shape[1] < 600 else 1
    vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    for m, col, th in (("none", BLUE, 3), ("adaptive", GREEN, 2)):
        x, y, w, h = [v * s for v in box[(i, m)]]
        cv2.rectangle(vis, (x, y), (x + w - 1, y + h - 1), col, th)
    d = round(out["none"][2] - out["adaptive"][2], 4)
    tag = "better" if d > 1e-9 else "worse" if d < -1e-9 else "same"
    recs.append(dict(id=i, src=SRC.get(it.category, it.category), ref=it.text, vis=b64(vis), d=d, tag=tag,
                     craft=out["none"], adap=out["adaptive"], bc=box[(i, "none")], ba=box[(i, "adaptive")]))
recs.sort(key=lambda r: (-r["d"], r["id"]))   # biggest adaptive gain first, worst last

n = len(recs); mc = sum(r["craft"][2] for r in recs) / n; ma = sum(r["adap"][2] for r in recs) / n
cnt = {t: sum(r["tag"] == t for r in recs) for t in ("better", "worse", "same")}
TAG = {"better": ("adaptive ดีกว่า", "#238443"), "worse": ("adaptive แย่กว่า", "#c33f3f"), "same": ("เท่ากัน", "#172b4d")}
e = html.escape
blocks = []
for k, r in enumerate(recs, 1):
    lab, col = TAG[r["tag"]]
    blocks.append(f"""<div class="blk"><div class="hd"><b>{k}. {e(r['id'])}</b> · {e(r['src'])}
<span class="tag" style="color:{col};border-color:{col}">{lab} (ΔCER {r['d']:+.3f})</span></div>
<img class="vis" src="{r['vis']}">
<div class="gt">ข้อความจริง: <span class="th">{e(r['ref'])}</span></div>
<table class="cmp"><tr><td class="c1"><span class="k b">CRAFT</span> CER {r['craft'][2]:.3f}<br>
<img src="{b64(r['craft'][0])}"><div class="th">{e(r['craft'][1]) or '<i>(ว่าง)</i>'}</div></td>
<td class="c1"><span class="k g">CRAFT + adaptive</span> CER {r['adap'][2]:.3f}<br>
<img src="{b64(r['adap'][0])}"><div class="th">{e(r['adap'][1]) or '<i>(ว่าง)</i>'}</div></td></tr></table></div>""")
table = [f"<tr><td>{k}</td><td>{e(r['id'])}</td><td>{r['craft'][2]:.3f}</td><td>{r['adap'][2]:.3f}</td>"
                f"<td style='color:{TAG[r['tag']][1]}'>{TAG[r['tag']][0]}</td></tr>" for k, r in enumerate(recs, 1)]
table = ["".join(table[:15]), "".join(table[15:])]
pages = "".join(f'<section class="pg">{"".join(blocks[j:j + 3])}</section>' for j in range(0, n, 3))
doc = f"""<!doctype html><html lang="th"><meta charset="utf-8"><style>
@page {{ size:A4; margin:14mm }}
body {{ font-family:'Sukhumvit Set','Thonburi','Tahoma',sans-serif; color:#172b4d; font-size:11pt; }}
h1 {{ font-size:18pt; margin:0 0 6px }} .th {{ font-size:12pt }}
.pg {{ page-break-before:always }} .blk {{ border:1px solid #d5dbe6; border-radius:8px; padding:8px 12px; margin-bottom:8px; page-break-inside:avoid }}
.hd {{ margin-bottom:6px }} .tag {{ float:right; border:1px solid; border-radius:6px; padding:0 6px; font-size:10pt }}
.vis {{ max-width:100%; max-height:105px; display:block; margin:4px 0 }}
.cmp {{ width:100%; border-collapse:collapse }} .c1 {{ width:50%; vertical-align:top; padding:4px 6px 0 0 }}
.c1 img {{ max-width:100%; max-height:58px; border:1px solid #d5dbe6; border-radius:6px; margin:3px 0 }}
.k {{ font-weight:bold }} .b {{ color:#345ae3 }} .g {{ color:#238443 }}

.sum td,.sum th {{ white-space:nowrap; border-bottom:1px solid #d5dbe6; padding:3px 8px; text-align:left; font-size:10pt }}
.big {{ font-size:13pt; margin:8px 0 }}
</style><body>
<h1>CRAFT vs CRAFT + adaptive α·h — 30 บรรทัด held-out</h1>
<p>ชุดข้อมูล thai-ocr-evaluation, แบ่ง seed 42 (ชุด held-out 30 บรรทัด), ภาพต้นฉบับ (clean). OCR: Tesseract tha, psm 7.<br>
<span class="b"><b>CRAFT</b></span> = ใช้กรอบจาก CRAFT ตรงๆ &nbsp; <span class="g"><b>CRAFT + adaptive</b></span> = หาหมึกที่แตะแถบ α·h (α=0.3, เลือกจากชุด tune) เหนือ/ใต้กรอบ แล้วขยายให้ครอบทั้งชิ้น (จำกัดไม่เกินกึ่งกลางถึงบรรทัดข้างเคียง)</p>
<p class="big">CER เฉลี่ย: <b class="b">CRAFT {mc:.3f}</b> &nbsp;·&nbsp; <b class="g">CRAFT + adaptive {ma:.3f}</b></p>
<p class="big">adaptive <b style="color:#238443">ดีกว่า {cnt['better']}</b> · <b style="color:#c33f3f">แย่กว่า {cnt['worse']}</b> · เท่ากัน {cnt['same']} บรรทัด</p>
<p>ในภาพบรรทัด: <b class="b">เส้นน้ำเงิน = กรอบ CRAFT</b>, <b class="g">เส้นเขียว = กรอบหลัง adaptive</b> (ถ้าทับกันแปลว่ากรอบเท่ากัน)</p>
<p>เรียงตามผลต่าง CER (CRAFT − adaptive): บรรทัดที่ adaptive ช่วยมากที่สุดอยู่ก่อน, แย่ที่สุดอยู่ท้าย; บรรทัดที่เท่ากันเรียงตามชื่อ</p>
<div style="display:flex;gap:18px">{''.join('<table class="sum"><tr><th>#</th><th>บรรทัด</th><th>CRAFT</th><th>adaptive</th><th>ผล</th></tr>' + t + '</table>' for t in table)}</div>
{pages}</body></html>"""
h = O / "craft_vs_adaptive_30.html"; h.write_text(doc, encoding="utf-8")
pdf = O / "craft_vs_adaptive_30.pdf"
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu",
                "--no-pdf-header-footer", f"--print-to-pdf={pdf}", h.as_uri()], check=True, capture_output=True)
import fitz
d = fitz.open(pdf); print("pages", d.page_count, "meanCRAFT", round(mc, 4), "meanAdaptive", round(ma, 4), cnt)
for p in (0, 1, d.page_count - 1):
    d[p].get_pixmap(dpi=110).save(str(O / f"craft_vs_adaptive_30_p{p + 1}.png"))
