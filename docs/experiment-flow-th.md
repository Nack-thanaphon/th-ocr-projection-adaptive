# Flow การทดลอง — ปรับกรอบบรรทัด (adaptive) เพื่อรักษาสระและวรรณยุกต์ในการรู้จำภาษาไทย

เอกสารนี้ไล่ตามลำดับที่ทำจริง ทุกตัวเลขอ้างอิงไฟล์ผลใน `out/` หรือ `RESULTS.md` ที่ระบุ ถ้าถามว่าค่าหนึ่งมาจากไหน ให้เปิดไฟล์ที่ระบุไว้

## 1. ภาพรวม

```mermaid
flowchart TD
    A[ข้อมูล: thai-ocr-evaluation<br/>58 บรรทัด มี GT] --> B[แบ่ง tune 28 / held-out 30<br/>sha256 seed 42]
    B --> C[ตรวจจับกรอบ<br/>CRAFT หรือ Projection]
    C --> D[ปรับกรอบ 4 วิธี<br/>original / symmetric / asymmetric / adaptive]
    D --> E[ครอปภาพ + ขอบขาว 10 px]
    E --> F[Tesseract 5.5.3<br/>tha, psm 7, oem 1]
    F --> G[วัด CER / WER เทียบ GT]
    G --> H{เลือกค่าจาก tune<br/>รายงานผลบน held-out}
    H --> I[ทดสอบความทนทาน<br/>stress: lowres, blur, skew, scan, tight]
    H --> J[เปลี่ยนภาษา OCR<br/>tha เทียบ tha+eng]
    J --> K[post-processing<br/>normalize, spell, TNC, WangchanBERTa]
    K --> L[รายงาน + สไลด์<br/>out/final-20261122/]
```

คำถามของงาน: ถ้าปรับกรอบบรรทัดตามสิ่งที่อยู่ในภาพ (ชิ้นหมึกที่ติดกับกรอบ) แล้ว CER ของ Tesseract ลดลงไหม และอะไรคือ error หลักที่เหลือ

## 2. ขั้นตอนตามลำดับเวลา

| ลำดับ | วันที่ (จากชื่อโฟลเดอร์/commit) | ทำอะไร | สคริปต์ | ผลที่ได้ |
|---|---|---|---|---|
| 0 | 1 พ.ย. 2569 | ตั้งโค้ดพื้นฐาน: `tbr/` (config, methods, ocr, cer) | — | commit `df9ecc1` |
| 1 | 9 พ.ย. 2569 | ดาวน์โหลดชุด thai-ocr-evaluation และสร้าง `boxes.json` (tight/full box) | `scripts/prepare_thai_ocr.py` | `data/thai-ocr-evaluation/` |
| 2 | 9 พ.ย. 2569 | รันวิธีปรับกรอบ 4 แบบ + oracle ทุกค่าพารามิเตอร์ บนทุกบรรทัด | `run_experiment.py` | `out/thai-ocr-evaluation/results.csv` (2030 แถว) |
| 3 | 11 พ.ย. 2569 | ทดสอบ alpha sweep กับ CRAFT และ tight | `scripts/alpha_sweep.py` | `out/craft-stress-20261111/alpha_sweep.json` |
| 4 | 11 พ.ย. 2569 | Stress test: CRAFT ตัดเครื่องหมายหรือไม่เมื่อภาพแย่ลง | `scripts/craft_stress.py` | `out/craft-stress-20261111/` (437 ไฟล์) |
| 5 | 11 พ.ย. 2569 | ทดลองการแก้คำหลัง OCR แบบแรก (word assembly) | `scripts/word_assembly.py` | `out/word-assembly-20261111/` |
| 6 | 11 พ.ย. 2569 | ทำซ้ำผลหลักจากต้นจนจบ | `scripts/repro_readout.py` | `out/repro-20261111/` |
| 7 | 12 พ.ย. 2569 | สร้างชุด craft-fail จาก PDF ราชการ (เกณฑ์ลงไว้ก่อนดูผล) | `scripts/build_craft_fail_set.py` | `out/craft-fail-20261112/` (ยังไม่มี GT ที่ตรวจแล้ว) |
| 8 | 12 พ.ย. 2569 | **รอบทางการ held-out**: CRAFT และ Projection + 4 วิธี ทั้ง clean และ tight | `scripts/rerun_20261112.py` | `out/rerun-20261112/summary.json` (ตัวเลขหลักของรายงาน) |
| 9 | 16 พ.ย. 2569 | ปรับจูนฝั่ง Tesseract: user-words, น้ำหนัก dictionary, LSTM matrix, LSTM fine-tune | (สคริปต์ `scripts/tess_tune_tesseract.py` อ้างใน RESULTS.md แต่ไม่พบไฟล์ในโฟลเดอร์ scripts) | `results/tess_tune/` ตามที่ระบุ (ไม่พบในโฟลเดอร์ปัจจุบัน) |
| 10 | 22 พ.ย. 2569 (ช่วง 14:58–15:53) | ตรวจ oracle, tha กับ tha+eng, post-processing, ยืนยันบน tune | `oracle_errors_20261122.py`, `lang_tha_eng_20261122.py`, `postproc_context_20261122.py`, `followup_tha_eng_20261122.py` | `out/oracle-`, `lang-`, `postproc-`, `followup-20261122/` |
| 11 | 22 พ.ย. 2569 (15:58) | สร้างภาพและ `numbers.json` จากไฟล์ผลเท่านั้น | `scripts/final_figures_20261122.py` | `out/final-20261122/` |
| 12 | 22–26 พ.ย. 2569 | สไลด์ บทพูด และรายงาน `report_th.tex` | `final_slides_20261122.py` | `out/final-20261122/report/report_th.pdf`, `out/final-presentation-20261126/` |

หมายเหตุ: วันที่มาจากชื่อโฟลเดอร์และเวลาแก้ไขไฟล์ล่าสุด (mtime) ไม่ใช่เวลาเริ่มจริง

## 3. ข้อมูล

- ชุด `openthaigpt/thai-ocr-evaluation` (Hugging Face, CC-BY-SA-4.0) ใช้เฉพาะ 58 บรรทัดที่มีข้อความอ้างอิง (GT) หมวด document, document_enth และ real_document
- `tight_box` = กรอบจำลองที่ตัดสระบน/ล่างหลุด (แถบตัวอักษรหลัก, `body_row_frac=0.35`)
- `full_box` = กรอบหมึกจริงจาก GT ใช้เป็น oracle เท่านั้น ไม่ใช้เป็นอินพุตของวิธีใด
- การแบ่งข้อมูล: `sha256("42:<line_id>") % 10000 < 5000` → tune 28 บรรทัด, held-out 30 บรรทัด แบ่งแบบกำหนดค่าได้ซ้ำ
- เงื่อนไขภาพ: `clean` = บรรทัดเดี่ยว, `tight` = ซ้อนบรรทัดหมวดเดียวกัน 3 บรรทัด เว้น 2 px (ภาพจำลอง ไม่ใช่สแกนจริง)

## 4. วิธีได้ตัวเลขแต่ละตัว

### 4.1 ตรวจจับกรอบ (2 ตัว)
- **CRAFT**: EasyOCR 1.7.2 บน CPU, `text_threshold=0.7`, `low_text=0.4`, `link_threshold=0.4`, `width_ths=1.0` (ค่าคงที่ ไม่ได้ปรับ)
- **Projection**: ผลรวมหมึกแนวนอน `frac=0.05` ตัดแถบที่สั้นกว่า 30% ของความสูงมัธยฐาน

### 4.2 ปรับกรอบ 4 วิธี (`tbr/methods/`)
1. **original**: กรอบเดิมจากตัวตรวจจับ
2. **symmetric**: ขยายบน-ล่างเท่ากัน `r·h`
3. **asymmetric**: ขยายบน `rt·h` ล่าง `rb·h`
4. **adaptive** (วิธีที่เสนอ): หา connected components ในแถบ `α·h` เหนือ/ใต้กรอบ ที่ทับกันในแนวนอน ถ้าชิ้นไหนแตะแถบ ให้ขยายกรอบให้ครอบทั้งชิ้น แต่ไม่เกินกึ่งกลางระหว่างบรรทัดข้างเคียง ไม่ใช้ GT

### 4.3 การกวาดพารามิเตอร์ (`run_experiment.py`)
- ค่า pad ที่ใช้: 0, 0.05, 0.10, 0.15, 0.20
- symmetric 5 ค่า, asymmetric 25 คู่ (5×5), adaptive 3 ค่า α (0.1, 0.2, 0.3), original 1, oracle 1 → **35 การรัน OCR ต่อหนึ่งบรรทัด**
- 58 บรรทัด × 35 = **2030 แถว** ใน `results.csv` (ตรวจแล้ว)

### 4.4 OCR และการวัดผล
- Tesseract 5.5.3, `--psm 7 --oem 1`, ภาษา `tha` (รอบแรก), ขอบขาว 10 px
- CER = Levenshtein หารความยาว GT หลัง NFC และตัดช่องว่างทั้งหมด (`tbr/eval/cer.py`)
- WER = ตัดคำด้วย PyThaiNLP `newmm` แล้วคำนวณ Levenshtein ระดับคำ
- ค่าสรุปเป็นค่าเฉลี่ยต่อบรรทัด (macro average)
- ความต่างรายคู่ต่อบรรทัด: bootstrap 95% CI 10,000 รอบ และ Wilcoxon signed-rank

### 4.5 เวลา
- มัธยฐานต่อบรรทัด (held-out clean, `rerun-20261112/per_line.json`): CRAFT 33.62 ms, Projection 0.12 ms, adaptive 0.12 ms, Tesseract 41.3 ms
- การรันเต็ม 2030 แถวใน `results.csv` ใช้เวลา OCR+ครอป รวมประมาณ 73 วินาที (ผลรวมคอลัมน์ `ms`)
- หน่วยความจำสูงสุดประมาณ 1.7 GB (ส่วนใหญ่ CRAFT/PyTorch)

## 5. ผลหลักและต้นทางของแต่ละตัวเลข

| ตัวเลขในรายงาน | ค่า | ไฟล์ต้นทาง |
|---|---|---|
| Projection + adaptive, tha, clean CER | 0.2351 | `out/rerun-20261112/summary.json` |
| Projection + adaptive, tha+eng, clean CER | **0.0802** (WER 0.2125) | `out/lang-20261122/summary.json` |
| CRAFT, tha+eng, clean CER | 0.1007 | เดียวกัน |
| Projection + adaptive, tha+eng, tight CER | 0.2184 | เดียวกัน |
| CRAFT, tha+eng, tight CER | **0.1750** | เดียวกัน |
| ผลต่าง tha+eng − tha (Projection + adaptive, clean) | −0.1549, CI [−0.300, −0.043] | `out/final-20261122/numbers.json` |
| หลัง normalize (clean CER) | 0.0776 | `out/followup-20261122/part2_postproc.json` |
| เฉลยกรอบหมึกจริง (oracle, clean tha) | 0.2299 | `out/oracle-20261122/summary.json` |

## 6. จุดที่ต้องพร้อมตอบ (ความเสี่ยงที่อาจารย์จะถาม)

1. **α = 0.3 ไม่ตรงกับผล sweep บน tight ทั้งหมด**
   `alpha_sweep.json` (11 พ.ย.) ให้ผลดีที่สุดบน tight ที่ α=0.4 (tune CER 0.4038 เทียบ 0.4603 ที่ α=0.3) และบน CRAFT ที่ α=0.3 รอบทางการใช้ α=0.3 ทุกเงื่อนไข จึงควรอธิบายว่าเลือกจากผล CRAFT หรือจากเหตุผลอื่น ห้ามเขียนว่า "เลือกจาก tune ทุกเงื่อนไข" จนกว่าจะอธิบายได้
2. **เลือก tha+eng หลังเห็นผล held-out** รายงานเขียนไว้แล้ว และได้ยืนยันบน tune (`followup-20261122/part1_lang_tune.json`) ผลบน tune ไปทางเดียวกัน แต่ Projection + adaptive บน tight มี CI แตะศูนย์
3. **ข้อมูลเล็ก**: held-out 30 บรรทัด ความต่างระหว่างวิธีบน tha ไม่มีนัยสำคัญ
4. **tight เป็นภาพจำลอง** วางบรรทัดชิด 2 px บนพื้นหลังต่างกัน ไม่ได้มาจากสแกนจริง
5. **ตัวตรวจจับ Projection บนภาพพื้นเทา** รวมหลายบรรทัดเป็นกรอบเดียวเมื่อไม่มีแถวว่างจริง (อธิบายในรายงานหัวข้อบรรทัดที่ชิดกัน)
6. **LSTM fine-tune (16 พ.ย.)** ไม่สำเร็จ: ข้าม 93% ของตัวอย่างเพราะเข้ารหัสไม่ได้ เหลือ 28 บรรทัด ไม่ควรรายงานเป็นผลหลัก
7. **craft-fail (190 บรรทัด)** ยังไม่มี GT ที่ตรวจแล้ว จึงยังไม่มีผล CER
8. **README เก่า**: `README.md` ยังมีหมายเหตุว่า "best param เลือกจากชุดเดียวกับที่วัด" ซึ่งเป็นสถานะตอนเริ่ม ควรอ่านประกอบกับรายงานที่แยก tune กับ held-out แล้ว

## 7. วิธีรันซ้ำ

```bash
cd tesseract-lab
.venv/bin/python scripts/prepare_thai_ocr.py          # สร้าง boxes.json
.venv/bin/python run_experiment.py --data thai-ocr-evaluation
.venv/bin/python scripts/alpha_sweep.py
.venv/bin/python scripts/rerun_20261112.py
.venv/bin/python scripts/lang_tha_eng_20261122.py
.venv/bin/python scripts/followup_tha_eng_20261122.py
.venv/bin/python scripts/final_figures_20261122.py
```

ต้องมี `/opt/homebrew/bin/tesseract` พร้อมภาษา `tha` และ `eng`

## 8. เวลาที่ใช้

- ช่วงวันที่ของการทดลองหลัก: 9–22 พ.ย. 2569 (ประมาณสองสัปดาห์นับจากวันที่ไฟล์แรกของชุดข้อมูล)
- เวลาคอมพิวเตอร์ของการรันแต่ละสคริปต์เป็นนาทีหรือต่ำกว่า: การรันเต็ม 2030 แถว ประมาณ 1–2 นาที, CRAFT บน 58 บรรทัดประมาณ 2 วินาที
- เวลาที่คนลงมือทำจริง (ชั่วโมง) ไม่มีบันทึกในเครื่อง ต้องประมาณจากความจำของผู้ทำ
