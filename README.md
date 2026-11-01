# tesseract-lab — ปรับกรอบข้อความ 4 วิธี → Tesseract (tha) → CER

## ติดตั้ง
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
ต้องมี `/opt/homebrew/bin/tesseract` + `tha` (ตั้งค่าทั้งหมดอยู่ที่ `tbr/config.py`: lang, psm=7, oem=1, pad ratios, α)

## ข้อมูล
- **thai-ocr-evaluation (HF, CC-BY-SA-4.0):** `.venv/bin/python scripts/prepare_thai_ocr.py`
  (ดาวน์โหลด + สร้าง `boxes.json`; ค่าเริ่มต้นหมวด document, document_enth, real_document)

`tight_box` = จำลอง detector ที่ตัดสระบน/ล่างหลุด (แถบตัวอักษรหลัก), `full_box` = กรอบหมึกจริง ใช้เป็น oracle ประเมินเท่านั้น

## รัน
```bash
.venv/bin/python run_experiment.py --data thai-ocr-evaluation [--no-crops]
```
ผลลัพธ์: `out/<data>/results.csv` (method,param,line_id,category,hyp,ref,cer,ms) + `out/<data>/crops/<method>/`

## 4 วิธี (`tbr/methods/`)
1. **original** — ใช้กรอบเดิม
2. **symmetric** — ขยายบน/ล่าง r·h เท่ากัน
3. **asymmetric** — ขยายบน rt·h ล่าง rb·h แยกกัน
4. **adaptive** (ที่เสนอ) — หา connected components ในแถบ α·h เหนือ/ใต้กรอบ ที่ซ้อนแนวนอนกับกรอบ แล้วขยายให้ครอบ; จำกัดด้วยกึ่งกลางระหว่างบรรทัดข้างเคียง; ไม่ใช้ GT

## โครงสร้าง
```
tbr/config.py  tbr/ocr.py  tbr/methods/{fixed,adaptive}.py
tbr/eval/{cer,summarize}.py  tbr/dataio/boxes.py
scripts/  run_experiment.py
```
หมายเหตุ: best param เลือกจากชุดเดียวกับที่วัด (มองโลกในแง่ดี) — ควรแยก held-out ภายหลัง

## Playground
See [PLAYGROUND.md](PLAYGROUND.md) (Next.js :3000 + FastAPI :8000).
