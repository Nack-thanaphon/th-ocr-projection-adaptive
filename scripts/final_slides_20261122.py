"""Final presentation slides (.pptx, Thai, speaker notes) + speaker script (.md). 2026-11-22.

Writes ONLY to out/final-20261122/. Figures come from final_figures_20261122.py; numbers are the
ones in out/final-20261122/numbers.json and the report (report/report_th.tex).
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out/final-20261122"
FIG = OUT / "figures"
FONT = "Sarabun"
NAVY = RGBColor(31, 58, 104)
ACCENT = RGBColor(196, 92, 38)
INK = RGBColor(28, 36, 48)
MUTED = RGBColor(92, 107, 122)
LIGHT = RGBColor(232, 238, 246)
WHITE = RGBColor(255, 255, 255)
SW, SH = Inches(13.333), Inches(7.5)


def style(run, size, color=INK, bold=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color   # solidFill must come before the font elements in <a:rPr>
    run.font.name = FONT         # <a:latin>
    # Thai is a complex script: PowerPoint takes its font from <a:cs>, not <a:latin>
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", FONT)


def add_text(slide, x, y, w, h, lines, size=22, color=INK, bold_first=False, bullet=False, spacing=6):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        bold = False
        if isinstance(ln, tuple):
            ln, bold = ln
        r = p.add_run()
        r.text = ("•  " if bullet else "") + ln
        style(r, size, color, bold or (bold_first and i == 0))
    return tb


def frame(prs, title, sub=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    bar = s.shapes.add_shape(1, 0, 0, SW, Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    add_text(s, Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.8), [title], size=32, color=NAVY, bold_first=True)
    acc = s.shapes.add_shape(1, Inches(0.62), Inches(1.15), Inches(0.9), Inches(0.06))
    acc.fill.solid(); acc.fill.fore_color.rgb = ACCENT; acc.line.fill.background()
    if sub:
        add_text(s, Inches(0.6), Inches(1.25), Inches(12.1), Inches(0.5), [sub], size=18, color=MUTED)
    return s


def picture(slide, name, x, y, max_w, max_h):
    p = FIG / name
    w, h = Image.open(p).size
    sc = min(max_w / w, max_h / h)
    pw, ph = int(w * sc), int(h * sc)
    slide.shapes.add_picture(str(p), x + (max_w - pw) // 2, y, Emu(pw), Emu(ph))


def table(slide, x, y, w, rows, col_w=None, size=16, highlight_row=None):
    t = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, Inches(0.42) * len(rows)).table
    for j in range(len(rows[0])):
        if col_w:
            t.columns[j].width = col_w[j]
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            r = c.text_frame.paragraphs[0].add_run()
            r.text = str(v)
            head = i == 0
            hl = highlight_row is not None and i == highlight_row
            style(r, size, WHITE if head else (ACCENT if hl and j > 0 else INK), bold=head or hl)
            c.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if head else (LIGHT if i % 2 == 0 else WHITE)
    return t


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


SCRIPT: list[tuple[str, str]] = []


def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = SW, SH
    CW = Inches(12.1)
    X0 = Inches(0.6)

    # 1 — title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(1, 0, 0, SW, SH); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    add_text(s, Inches(0.9), Inches(1.7), Inches(11.7), Inches(2.0),
             ["การปรับขอบเขตบริเวณข้อความเพื่อรักษาสระและวรรณยุกต์", "ในการรู้จำข้อความภาษาไทย"], size=32, color=WHITE, bold_first=True)
    s.shapes[-1].text_frame.paragraphs[1].runs[0].font.bold = True
    add_text(s, Inches(0.9), Inches(4.0), Inches(11.5), Inches(0.6),
             ["Text Region Boundary Refinement for Preserving Thai Vowels and Tone Marks in OCR"], size=18, color=LIGHT)
    add_text(s, Inches(0.9), Inches(5.2), Inches(11.5), Inches(1.2),
             ["Thanaphon Kallaprapruek", "วศ.ม. (วิศวกรรมคอมพิวเตอร์) มหาวิทยาลัยมหิดล · การนำเสนอผลการทดลอง"], size=20, color=WHITE)
    n = """สวัสดีครับ ผมธนพลครับ วันนี้จะนำเสนอผลการทดลองของงานเรื่องการปรับขอบเขตบริเวณข้อความ เพื่อรักษาสระและวรรณยุกต์ในการรู้จำข้อความภาษาไทย
ขอเล่าข้อสรุปไว้ก่อนเลยครับ: วิธีปรับกรอบที่เสนอตัดภาพได้ดีแล้ว แต่สิ่งที่ลด error ได้มากที่สุดกลับเป็นการตั้งภาษาของ OCR ให้ตรงกับเนื้อหาเอกสาร ซึ่งเดี๋ยวจะแสดงหลักฐานทีละขั้นครับ"""
    notes(s, n); SCRIPT.append(("1. ชื่อเรื่อง", n))

    # 2 — problem
    s = frame(prs, "ปัญหา: กรอบแคบตัดสระและวรรณยุกต์ทิ้ง", "ภาษาไทยวางสระและวรรณยุกต์ไว้เหนือ/ใต้พยัญชนะ")
    add_text(s, X0, Inches(1.9), Inches(5.6), Inches(4.8), [
        "กรอบบรรทัดจาก detector มักพอดีกับตัวอักษรหลัก",
        "สระบน/ล่างและวรรณยุกต์อยู่นอกกรอบ → OCR ไม่เห็น",
        "ขยายกรอบมากไป → ดึงบรรทัดข้างเคียงเข้ามาปน",
        ("คำถาม: ปรับกรอบตามเนื้อหาภาพแล้ว CER ลดลงไหม?", True),
    ], size=22, bullet=True, spacing=14)
    picture(s, "07_method_alpha_h.png", Inches(6.4), Inches(1.9), Inches(6.5), Inches(4.8))
    n = """ปัญหาที่งานนี้สนใจคือ ภาษาไทยมีสระและวรรณยุกต์ที่อยู่เหนือและใต้พยัญชนะ กรอบบรรทัดที่ตัวตรวจจับให้มามักพอดีกับตัวอักษรหลัก ทำให้ไม้เอกหรือสระอุถูกตัดทิ้งก่อนถึง OCR
แต่ถ้าขยายกรอบมากเกินไป ก็จะดึงบรรทัดข้างบนหรือข้างล่างเข้ามาปน คำถามของงานจึงเป็นว่า ถ้าปรับกรอบตามสิ่งที่อยู่ในภาพจริง ๆ ความผิดพลาดระดับตัวอักษร หรือ CER จะลดลงได้ไหมครับ"""
    notes(s, n); SCRIPT.append(("2. ปัญหา", n))

    # 3 — method
    s = frame(prs, "วิธีที่ใช้: Projection + adaptive (CPU อย่างเดียว)", "ไม่ฝึกโมเดลใหม่ — ปรับเฉพาะกรอบที่ส่งให้ OCR")
    picture(s, "01_pipeline.png", X0, Inches(1.85), CW, Inches(2.6))
    add_text(s, X0, Inches(4.7), CW, Inches(2.4), [
        "Projection: หาบรรทัดจากกราฟผลรวมหมึกแนวนอน (เร็วมาก ไม่ต้องใช้โมเดล)",
        "Adaptive: ค้นหาส่วนของตัวอักษรในแถบ 0.3 เท่าความสูงบรรทัด เหนือ/ใต้กรอบ แล้วขยายให้ครอบทั้งชิ้น",
        "จำกัดไม่ให้เกินกึ่งกลางระหว่างบรรทัดข้างเคียง และไม่ใช้ข้อมูลเฉลยขณะทำงาน",
    ], size=20, bullet=True, spacing=10)
    n = """ระบบที่ใช้มีขั้นตอนตามภาพครับ เริ่มจากหาตำแหน่งบรรทัดด้วย projection คือดูผลรวมของหมึกในแต่ละแถว ซึ่งเร็วมากและไม่ต้องใช้โมเดล
จากนั้นขั้นที่เสนอคือ adaptive: มองหาชิ้นส่วนของตัวอักษรในแถบเหนือและใต้กรอบ สูงประมาณ 0.3 เท่าของความสูงบรรทัด ถ้าเจอก็ขยายกรอบให้ครอบชิ้นนั้นทั้งชิ้น แต่ไม่ให้เกินกึ่งกลางกับบรรทัดข้างเคียง
แล้วส่งให้ Tesseract อ่าน ทุกขั้นรันบน CPU และไม่มีการฝึกโมเดลใหม่ครับ"""
    notes(s, n); SCRIPT.append(("3. วิธีที่ใช้", n))

    # 4 — data & metrics
    s = frame(prs, "ข้อมูลและการวัดผล")
    add_text(s, X0, Inches(1.6), Inches(6.2), Inches(5.4), [
        ("ข้อมูล", True),
        "thai-ocr-evaluation (Hugging Face) 58 บรรทัด",
        "แบ่ง tune 28 บรรทัด (เลือกค่า) / held-out 30 บรรทัด (รายงานผล)",
        ("เงื่อนไขภาพ", True),
        "clean: บรรทัดเดี่ยวตามต้นฉบับ",
        "tight: วาง 3 บรรทัดชิดกัน 2 px (จำลอง)",
    ], size=21, spacing=8)
    add_text(s, Inches(6.9), Inches(1.6), Inches(5.9), Inches(5.4), [
        ("เปรียบเทียบ", True),
        "CRAFT, Projection, + adaptive / symmetric / asymmetric",
        ("OCR", True),
        "Tesseract 5.5.3 · PSM 7 · OEM 1",
        ("ตัวชี้วัด", True),
        "CER (ตัวอักษร) · WER (คำ, ตัดคำด้วย newmm)",
        "ผลต่างต่อบรรทัด + bootstrap 95% CI",
    ], size=21, spacing=8)
    n = """ข้อมูลที่ใช้คือชุด thai-ocr-evaluation จาก Hugging Face มี 58 บรรทัด ผมแบ่งเป็นชุด tune 28 บรรทัดไว้เลือกค่าพารามิเตอร์ และชุด held-out 30 บรรทัดไว้รายงานผล เพื่อไม่ให้เลือกค่าจากข้อมูลที่ใช้วัดเอง
มีสองเงื่อนไข คือ clean เป็นบรรทัดเดี่ยวตามต้นฉบับ และ tight เป็นการจำลองบรรทัดชิดกัน โดยวางสามบรรทัดห่างกันแค่ 2 พิกเซล
วัดผลด้วย CER คือความผิดระดับตัวอักษร และ WER คือระดับคำ และเปรียบเทียบแบบจับคู่ต่อบรรทัด พร้อมช่วงความเชื่อมั่น 95 เปอร์เซ็นต์ครับ"""
    notes(s, n); SCRIPT.append(("4. ข้อมูลและการวัดผล", n))

    # 5 — first results (tha)
    s = frame(prs, "ผลรอบแรก: กรอบดีขึ้น แต่ CER ลดลงนิดเดียว", "OCR ภาษาไทยอย่างเดียว (tha) · held-out 30 บรรทัด")
    table(s, X0, Inches(1.95), Inches(8.4), [
        ["วิธี", "Clean CER", "Tight CER"],
        ["CRAFT", "0.2375", "0.3254"],
        ["CRAFT + adaptive", "0.2625", "0.6132"],
        ["Projection", "0.2478", "0.3504"],
        ["Projection + adaptive", "0.2351", "0.2847"],
        ["Projection + symmetric", "0.2363", "0.3388"],
    ], col_w=[Inches(4.0), Inches(2.2), Inches(2.2)], size=18, highlight_row=4)
    add_text(s, Inches(9.3), Inches(1.95), Inches(3.6), Inches(4.8), [
        ("ดีที่สุดทั้งสองเงื่อนไข", True),
        "แต่ clean ต่างจาก CRAFT แค่ 0.0024",
        "ไม่มีนัยสำคัญ (p = 1.00)",
        ("→ ทำไมถึงลดน้อย?", True),
    ], size=20, spacing=12)
    n = """ผลรอบแรกตอนตั้ง OCR เป็นภาษาไทยอย่างเดียวครับ Projection บวก adaptive ได้ CER ต่ำที่สุดทั้งสองเงื่อนไข และบนบรรทัดชิดดีกว่าวิธีอื่นชัด
แต่บนบรรทัดปกติ ต่างจาก CRAFT แค่ 0.0024 และทดสอบทางสถิติแล้วไม่มีนัยสำคัญ ซึ่งตอนแรกน่าแปลกใจ เพราะดูด้วยตาแล้วกรอบครอบวรรณยุกต์ได้ครบขึ้นจริง ผมเลยทดลองเพิ่มเพื่อหาว่าทำไมครับ"""
    notes(s, n); SCRIPT.append(("5. ผลรอบแรก", n))

    # 6 — why
    s = frame(prs, "ทำไม CER ลดน้อย: error ไม่ได้มาจากการตัดภาพ")
    picture(s, "03_error_source.png", X0, Inches(1.5), CW, Inches(3.9))
    add_text(s, X0, Inches(5.55), CW, Inches(1.8), [
        "ตัดด้วยกรอบหมึกจริงจากเฉลย ก็ได้ CER 0.2299 — ไม่ต่างจากของเรา (0.2351)",
        "ตำแหน่งที่ผิดเป็นสระ/วรรณยุกต์เพียง 9–15% ที่เหลือคือตัวอักษรอื่นที่อ่านผิด",
    ], size=19, bullet=True, spacing=6)
    n = """ผมตรวจสามอย่างครับ อย่างแรก ลองตัดด้วยกรอบหมึกจริงจากเฉลย ซึ่งควรเป็นกรอบที่ดีมาก ก็ได้ CER 0.2299 แทบไม่ต่างจากของเรา แปลว่าการปรับกรอบเหลือช่องให้ลดได้น้อย
อย่างที่สอง ดูตำแหน่งที่ผิดทีละตัวอักษร พบว่าเป็นสระหรือวรรณยุกต์แค่ 9 ถึง 15 เปอร์เซ็นต์
และอย่างที่สามซึ่งสำคัญที่สุด 79 เปอร์เซ็นต์ของ CER มาจาก 18 บรรทัดที่มีภาษาอังกฤษหรือตัวเลข เพราะเราตั้ง OCR ให้อ่านภาษาไทยอย่างเดียว มันจึงพยายามอ่านคำอังกฤษเป็นตัวไทยครับ"""
    notes(s, n); SCRIPT.append(("6. ทำไม CER ลดน้อย", n))

    # 7 — tha+eng
    s = frame(prs, "แก้ที่ต้นเหตุ: ตั้ง OCR เป็น tha+eng")
    picture(s, "02_cer_lang.png", X0, Inches(1.45), CW, Inches(4.5))
    add_text(s, X0, Inches(6.05), CW, Inches(1.2), [
        ("Projection + adaptive (clean): CER 0.235 → 0.080 · WER 0.667 → 0.213 · 95% CI ของผลต่าง [−0.300, −0.043]", True),
    ], size=19, color=ACCENT)
    n = """พอรู้ต้นเหตุ ผมเปลี่ยนแค่ภาษาของ OCR เป็นไทยบวกอังกฤษ โดยใช้กรอบเดิมทุกกรอบ
ผลคือ CER ของ Projection บวก adaptive ลดจาก 0.235 เหลือ 0.080 ลดลงประมาณสองในสาม และ WER ลดจาก 0.667 เหลือ 0.213 ช่วงความเชื่อมั่นไม่คร่อมศูนย์ จึงเป็นความต่างที่เชื่อถือได้
และตอนนี้บนบรรทัดปกติ วิธีของเราดีกว่า CRAFT ชัดเจนขึ้น คือ 0.080 เทียบกับ 0.101 ครับ"""
    notes(s, n); SCRIPT.append(("7. เปลี่ยนเป็น tha+eng", n))

    # 8 — examples
    s = frame(prs, "ตัวอย่าง: กรอบเดียวกัน ต่างแค่ภาษา OCR")
    picture(s, "04_examples_lang.png", X0, Inches(1.45), CW, Inches(5.6))
    n = """นี่คือตัวอย่างจริงครับ กรอบเดียวกันทุกบรรทัด ต่างกันแค่ภาษาที่ให้ OCR อ่าน
คำว่า NAME ถ้าอ่านเป็นภาษาไทยอย่างเดียวจะได้ "ผิผมหธี" แต่พอเพิ่มภาษาอังกฤษก็อ่านถูก ตัวเลข 2,000.00 และคำว่า Smart Watch ก็เช่นกัน
ส่วนบรรทัดที่เป็นภาษาไทยล้วน CER เท่าเดิม แปลว่าการเพิ่มภาษาอังกฤษไม่ได้ทำให้การอ่านภาษาไทยแย่ลงครับ"""
    notes(s, n); SCRIPT.append(("8. ตัวอย่าง", n))

    # 9 — tune confirmation
    s = frame(prs, "ยืนยันบนชุด tune (ข้อมูลที่ไม่ได้ใช้ตัดสินใจ)", "เลือก tha+eng หลังดูผล held-out จึงตรวจซ้ำบน tune 28 บรรทัด")
    table(s, X0, Inches(2.0), Inches(9.0), [
        ["tune 28 บรรทัด", "CER tha", "CER tha+eng", "95% CI ผลต่าง"],
        ["Clean · CRAFT", "0.392", "0.177", "[−0.351, −0.097]"],
        ["Clean · Projection + adaptive", "0.356", "0.169", "[−0.320, −0.073]"],
        ["Tight · CRAFT", "0.439", "0.218", "[−0.379, −0.090]"],
        ["Tight · Projection + adaptive", "0.446", "0.319", "[−0.271, +0.005]"],
    ], col_w=[Inches(3.6), Inches(1.4), Inches(1.6), Inches(2.6)], size=18, highlight_row=2)
    add_text(s, Inches(9.9), Inches(2.0), Inches(3.0), Inches(4.5), [
        "ไปทางเดียวกันทุกเงื่อนไข",
        "ข้อสรุปไม่ได้เกิดจากการเลือกข้อมูล",
    ], size=19, spacing=12)
    n = """มีจุดที่ต้องระวังครับ ผมตัดสินใจเปลี่ยนภาษาหลังจากเห็นผลบนชุด held-out แล้ว ถ้ารายงานแค่ held-out อาจถูกมองว่าเลือกตามข้อมูลที่ใช้วัด
ผมจึงรันซ้ำบนชุด tune ซึ่งเป็นอีกชุดหนึ่ง ผลไปทางเดียวกันทุกเงื่อนไข CER ลดลงประมาณครึ่งหนึ่ง มีแค่กรณีบรรทัดชิดของวิธีเราที่ช่วงความเชื่อมั่นแตะศูนย์เล็กน้อย ข้อสรุปเรื่องภาษาจึงเชื่อถือได้ครับ"""
    notes(s, n); SCRIPT.append(("9. ยืนยันบนชุด tune", n))

    # 10 — post-processing
    s = frame(prs, "Post-processing: ช่วยได้น้อย ใช้แค่ normalize")
    picture(s, "05_postproc.png", X0, Inches(1.45), CW, Inches(3.9))
    add_text(s, X0, Inches(5.5), CW, Inches(1.8), [
        "Normalize: ช่วยเล็กน้อย ไม่ทำให้บรรทัดไหนแย่ลง (0.0802 → 0.0776)",
        "Spell / WangchanBERTa: แก้คำที่ถูกให้ผิด เช่น ไอแอพพ์ → ไออพพะ, จึง → จึ่ง",
    ], size=19, bullet=True, spacing=6)
    n = """ผมลอง post-processing สี่แบบหลัง OCR ครับ คือ normalize ที่จัดรูปตัวอักษร, spell correction ด้วยพจนานุกรม, การเลือกคำด้วยความถี่คู่คำจากคลังข้อความแห่งชาติ TNC และการเลือกคำด้วยโมเดลภาษา WangchanBERTa โดยเลือกเกณฑ์จากชุด tune ทั้งหมด
ผลคือ normalize ช่วยเล็กน้อยและไม่ทำให้บรรทัดไหนแย่ลง ส่วนแบบอื่นช่วยได้ไม่มาก บางครั้งแก้คำที่ถูกอยู่แล้วให้ผิด เช่นชื่อเฉพาะ ไอแอพพ์ หรือคำว่า จึง ที่ถูกแก้เป็น จึ่ง ระบบสุดท้ายจึงใช้แค่ normalize ครับ"""
    notes(s, n); SCRIPT.append(("10. Post-processing", n))

    # 11 — tight failure
    s = frame(prs, "จุดอ่อนที่เหลือ: บรรทัดที่ชิดกัน")
    picture(s, "06_tight_failure.png", X0, Inches(1.4), CW, Inches(5.9))
    n = """จุดอ่อนที่เหลือคือบรรทัดที่ชิดกันครับ เมื่อใช้ไทยบวกอังกฤษ วิธีของเราบนบรรทัดชิดได้ CER 0.218 แย่กว่า CRAFT ที่ได้ 0.175
ผมดูทีละบรรทัดแล้วพบว่า ปัญหาไม่ได้อยู่ที่ขั้นปรับกรอบ แต่อยู่ที่ขั้นหาบรรทัด ภาพที่เป็นภาพถ่ายมีพื้นหลังสีเทา พอวางชิดกัน 2 พิกเซลก็ไม่มีแถวที่ว่างให้แยกบรรทัด projection จึงรวมสามบรรทัดเป็นกรอบเดียว แล้ว OCR ก็ไปอ่านบรรทัดอื่นแทน
ข้อควรระวังคือเงื่อนไขนี้เป็นภาพจำลอง ซึ่งอาจยากกว่าเอกสารสแกนจริงครับ"""
    notes(s, n); SCRIPT.append(("11. บรรทัดชิด", n))

    # 12 — speed
    s = frame(prs, "ความเร็ว: Projection + adaptive เร็วกว่า CRAFT ~140 เท่า", "ค่ามัธยฐานต่อบรรทัด · clean held-out · หาบรรทัด + ปรับกรอบ 0.24 ms เทียบ CRAFT 33.6 ms")
    table(s, X0, Inches(2.0), Inches(7.6), [
        ["ขั้นตอน", "เวลา (ms)"],
        ["ตรวจจับด้วย CRAFT", "33.62"],
        ["ตรวจจับด้วย Projection", "0.12"],
        ["ปรับกรอบ adaptive", "0.12"],
        ["Tesseract OCR", "41.3"],
    ], col_w=[Inches(5.0), Inches(2.6)], size=20, highlight_row=2)
    add_text(s, Inches(8.6), Inches(2.0), Inches(4.3), Inches(4.5), [
        "Projection + adaptive รวม 0.24 ms",
        "CRAFT ต้องโหลด PyTorch ใช้ RAM ราว 1.7 GB",
        ("→ เหมาะกับเครื่องที่ไม่มี GPU", True),
    ], size=20, spacing=12)
    n = """อีกข้อดีคือความเร็วครับ การหาบรรทัดด้วย projection ใช้เวลาประมาณ 0.12 มิลลิวินาทีต่อบรรทัด บวกขั้นปรับกรอบอีก 0.12 รวมเป็น 0.24 มิลลิวินาที ขณะที่ CRAFT ใช้ประมาณ 34 มิลลิวินาที และต้องโหลด PyTorch ใช้หน่วยความจำราว 1.7 กิกะไบต์
ดังนั้นบนบรรทัดปกติ วิธีของเราทั้งแม่นกว่าและเร็วกว่ามาก เหมาะกับระบบที่รันบน CPU ครับ"""
    notes(s, n); SCRIPT.append(("12. ความเร็ว", n))

    # 13 — conclusion
    s = frame(prs, "สรุป")
    add_text(s, X0, Inches(1.6), CW, Inches(5.6), [
        ("1.  Projection + adaptive ตัดภาพได้ดี และเร็วกว่า CRAFT มาก", True),
        "     บนบรรทัดปกติได้ CER ต่ำที่สุด (0.080 เทียบ CRAFT 0.101)",
        ("2.  ภาษาของ OCR สำคัญที่สุด", True),
        "     tha → tha+eng ลด CER จาก 0.235 เหลือ 0.080 ยืนยันทั้ง tune และ held-out",
        ("3.  Post-processing ช่วยได้น้อย", True),
        "     ใช้แค่ normalize · ระบบสุดท้าย CER 0.078 · WER 0.213",
        ("4.  จุดอ่อน: บรรทัดชิด", True),
        "     projection รวมหลายบรรทัดเมื่อพื้นหลังไม่สม่ำเสมอ",
    ], size=26, spacing=8)
    n = """สรุปครับ ข้อแรก วิธีที่เสนอตัดภาพได้ดีและเร็วกว่า CRAFT มาก บนบรรทัดปกติได้ CER ต่ำที่สุด
ข้อที่สอง ซึ่งเป็นข้อค้นพบหลักของงาน คือการตั้งภาษาของ OCR ให้ตรงกับเอกสาร ลด CER ได้มากกว่าการปรับกรอบหลายเท่า
ข้อที่สาม post-processing ช่วยได้น้อย ระบบสุดท้ายจึงใช้แค่ normalize ได้ CER 0.078 และ WER 0.213
และข้อสุดท้าย จุดอ่อนที่เหลือคือบรรทัดที่ชิดกัน ซึ่งปัญหาอยู่ที่ขั้นหาบรรทัดครับ"""
    notes(s, n); SCRIPT.append(("13. สรุป", n))

    # 14 — limitations & future work
    s = frame(prs, "ข้อจำกัดและงานต่อ")
    add_text(s, X0, Inches(1.6), Inches(5.9), Inches(5.6), [
        ("ข้อจำกัด", True),
        "held-out มีแค่ 30 บรรทัด",
        "บรรทัดชิดเป็นภาพจำลอง",
        "กรอบหมึกจริงใช้เป็นค่าอ้างอิง ไม่ใช่เพดาน",
        "WER ขึ้นกับตัวตัดคำ (newmm)",
    ], size=24, spacing=16)
    add_text(s, Inches(6.9), Inches(1.6), Inches(6.0), Inches(5.6), [
        ("งานต่อ", True),
        "แยกบรรทัดที่จุดต่ำสุดของกราฟ projection แทนการหาแถวว่าง",
        "fine-tune Tesseract กับวรรณยุกต์ (เสียง/เสี่ยง)",
        "ตรวจเฉลยชุดเอกสารราชการ 190 บรรทัด เพื่อทดสอบกับเอกสารจริง",
    ], size=24, spacing=16)
    add_text(s, X0, Inches(6.4), CW, Inches(0.6), ["ขอบคุณครับ · คำถาม / ข้อเสนอแนะ"], size=22, color=NAVY, bold_first=True)
    n = """ข้อจำกัดของงานคือ ชุดทดสอบมีแค่ 30 บรรทัด เงื่อนไขบรรทัดชิดเป็นภาพจำลอง และกรอบหมึกจริงใช้เป็นค่าอ้างอิงเท่านั้น เพราะบนชุด tune Tesseract อ่านกรอบที่พอดีหมึกได้แย่กว่ากรอบของเรา
งานต่อที่ตรงกับปัญหาที่เหลือมีสามเรื่อง คือ ปรับการแยกบรรทัดของ projection ให้แยกที่จุดต่ำสุดของกราฟ, fine-tune Tesseract ให้แยกวรรณยุกต์ได้ดีขึ้น เช่น เสียงกับเสี่ยง และตรวจเฉลยชุดเอกสารราชการอีก 190 บรรทัดเพื่อทดสอบกับเอกสารจริง
ขอบคุณครับ ยินดีรับคำถามและข้อเสนอแนะครับ"""
    notes(s, n); SCRIPT.append(("14. ข้อจำกัดและงานต่อ", n))

    out = OUT / "slides_th.pptx"
    prs.save(out)
    md = ["# บทพูดประกอบสไลด์ — การนำเสนอผลการทดลอง", "",
          "เวลาโดยประมาณ ~12–14 นาที (ประมาณ 1 นาทีต่อสไลด์) · ตัวเลขทั้งหมดตรงกับ report_th.pdf", ""]
    for t, txt in SCRIPT:
        md += [f"## {t}", "", txt.strip(), ""]
    (OUT / "speaker_script_th.md").write_text("\n".join(md))
    print("wrote", out, "and speaker_script_th.md;", len(prs.slides), "slides")


if __name__ == "__main__":
    build()
