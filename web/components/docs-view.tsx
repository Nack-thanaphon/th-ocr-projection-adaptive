"use client";
import { useEffect, useRef } from "react";
import { Network, Workflow, Ruler, BookOpen } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const ARCH = `flowchart LR
  subgraph UI["Next.js UI (localhost:3000)"]
    S[Single] --- C[Compare] --- B[Batch]
  end
  UI <-->|HTTP JSON / image| API["FastAPI (localhost:8000)"]
  API <--> TBR["tbr: box refinement<br/>original / symmetric / asymmetric / adaptive"]
  TBR --> TES["Tesseract OCR (tha)"]
  DATA[("thai-ocr-evaluation<br/>images + Expected")] --> API
  TES --> CER["CER metric"]
  CER --> API`;

const FLOW = `flowchart TD
  A[Input image line] --> D[Detector box]
  D --> O[original]
  D --> SY["symmetric (pad r)"]
  D --> AS["asymmetric (rt / rb)"]
  D --> AD["adaptive (alpha)"]
  O & SY & AS & AD --> T[Crop + Tesseract OCR]
  T --> M["CER vs Expected"]
  M --> R["Comparison table / Batch summary"]
  R --> P[Save image PNG]`;

function Mermaid({ id, code }: { id: string; code: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let alive = true;
    (async () => {
      const m = (await import("mermaid")).default;
      m.initialize({ startOnLoad: false, theme: "neutral", securityLevel: "loose" });
      const { svg } = await m.render(id, code);
      if (alive && ref.current) ref.current.innerHTML = svg;
    })();
    return () => { alive = false; };
  }, [id, code]);
  return <div ref={ref} className="flex justify-center overflow-x-auto [&_svg]:max-w-full" />;
}

const ANNOTATIONS: [string, string][] = [
  ["ภาพรวมงานนี้ทำอะไร", "Tesseract ชอบอ่านสระบน/ล่างของภาษาไทยหลุด เพราะกรอบที่ตัดภาพ \"เตี้ยไป\" จนตัดสระทิ้ง เราเลยลอง \"ขยายกรอบ\" หลายแบบ แล้วดูว่าแบบไหนทำให้อ่านถูกมากขึ้น"],
  ["original", "ใช้กรอบเดิม ไม่ขยายเลย — เป็นตัวตั้งไว้เทียบ (baseline)"],
  ["symmetric", "ขยายกรอบขึ้นบนและลงล่างเท่ากัน"],
  ["asymmetric", "ขยายบนกับล่างไม่เท่ากัน (เช่น บนมากกว่า เพราะสระบน/วรรณยุกต์ของไทยสูงกว่า)"],
  ["adaptive", "ขยายตามความสูงของบรรทัดนั้นๆ บรรทัดตัวใหญ่ก็ขยายมาก ตัวเล็กก็ขยายน้อย ไม่ใช้ค่าคงที่"],
  ["α·h (alpha คูณ h)", "h = ความสูงของกรอบ, α = สัดส่วนที่จะขยาย เช่น α = 0.2 และ h = 50 px → ขยายเพิ่ม 10 px ปรับ α ได้จากสไลด์"],
  ["Expected", "ข้อความคำตอบที่ถูกต้อง (เดิมเรียก GT / Ground Truth) ใช้เทียบกับสิ่งที่ OCR อ่านได้"],
  ["CER (Character Error Rate)", "สัดส่วนตัวอักษรที่อ่านผิด/ขาด/เกิน เทียบกับ Expected เช่น 10 ตัวผิด 1 ตัว = 0.10 ยิ่งต่ำยิ่งดี 0 = ถูกทุกตัว"],
  ["mean CER", "ค่าเฉลี่ย CER ของทุกบรรทัดที่รัน ใช้สรุปทั้งชุด"],
  ["accuracy", "ความแม่นโดยประมาณ ≈ 1 − CER เช่น CER 0.10 → แม่นราว 90% (ไม่ใช่ F1 / precision / recall)"],
  ["latency (เวลาอ่าน)", "เวลาที่ engine ใช้อ่านหนึ่งภาพ แสดงเป็น ms หรือ s ยิ่งน้อยยิ่งเร็ว"],
  ["Box source: tight", "กรอบแบบจำลองที่ตั้งใจให้แนบตัวอักษรมากจนตัดสระ ใช้ทดสอบว่าการขยายกรอบช่วยได้ไหม"],
  ["Box source: CRAFT", "กรอบจริงจากโมเดลหาตำแหน่งข้อความชื่อ CRAFT (ตรงตาม proposal) กรอบมักสูงพอครอบสระอยู่แล้ว การขยายจึงช่วยน้อยกว่า"],
  ["errors_only", "เลือกเฉพาะบรรทัดที่ Tesseract อ่านผิดตั้งแต่แรก (original CER > 0) เพื่อดูว่าวิธีขยายกรอบ \"ช่วยแก้\" ได้จริงไหม"],
  ["held-out: tune / test", "แบ่งข้อมูลเป็น 2 ส่วน: tune ใช้หาค่า α ที่ดีสุด, test ใช้วัดผลจริงโดยไม่เคยเห็นมาก่อน — กันการ \"โกงข้อสอบ\" ผลจาก test จึงน่าเชื่อถือกว่า"],
  ["Tesseract", "OCR แบบเปิดฟรี รันบนเครื่องเรา เร็ว (หลักสิบ ms) แต่อ่านไทยพลาดบ่อยกว่า"],
  ["Typhoon", "OCR ที่ใช้ AI ภาษาไทย เรียกผ่าน API (ใช้ token/เสียเงิน) มักแม่นกว่ามาก แต่ช้ากว่า (ราว 1 วินาที) จึงต้องกดปุ่ม Run เอง"],
  ["Compare: winner", "การ์ดสรุปว่า engine + วิธีไหน แม่นสุด (CER ต่ำสุด) และเร็วสุด (เวลาน้อยสุด)"],
  ["Compare: diff", "ส่วนต่างระหว่างตัวเลือก เช่น CER ต่างกัน 0.15 = แม่นกว่า ~15 จุด, เวลา +800 ms = ช้ากว่า 0.8 วินาที ช่วยตัดสินว่าแลกความเร็วกับความแม่นคุ้มไหม"],
];

export function DocsView() {
  return (
    <div className="space-y-6">
      <Card><CardHeader><CardTitle className="flex items-center gap-2"><Network className="h-5 w-5" />สถาปัตยกรรมระบบ (System Architecture)</CardTitle></CardHeader>
        <CardContent className="space-y-3"><Mermaid id="arch" code={ARCH} />
          <p className="text-sm text-muted-foreground">หน้าเว็บ Next.js ส่งภาพและค่าพารามิเตอร์ไปที่ FastAPI จากนั้น API เรียกโมดูล tbr ปรับกรอบตาม 4 วิธี แล้วให้ Tesseract อ่านข้อความ และคำนวณ CER เทียบกับคำตอบจริงจากชุดข้อมูล thai-ocr-evaluation ใช้ได้ทั้ง 3 โหมด คือ Single, Compare และ Batch</p></CardContent></Card>
      <Card><CardHeader><CardTitle className="flex items-center gap-2"><Workflow className="h-5 w-5" />ขั้นตอนการทดลอง (Experiment Flow)</CardTitle></CardHeader>
        <CardContent className="space-y-3"><Mermaid id="flow" code={FLOW} />
          <p className="text-sm text-muted-foreground">เริ่มจากภาพบรรทัดข้อความ ได้กรอบจาก detector แล้วปรับกรอบด้วย 4 วิธี (original, symmetric, asymmetric, adaptive) ตัดภาพตามกรอบให้ Tesseract อ่าน วัดความผิดพลาดด้วย CER (ยิ่งต่ำยิ่งดี) แล้วสรุปเป็นตารางและบันทึกเป็นภาพสำหรับใส่ในงานวิจัย</p></CardContent></Card>
      <Card><CardHeader><CardTitle className="flex items-center gap-2"><Ruler className="h-5 w-5" />หลักการวัดผล (Metrics)</CardTitle></CardHeader>
        <CardContent className="space-y-4 text-sm leading-relaxed">
          <div><h3 className="font-semibold">1. CER (Character Error Rate)</h3>
            <p className="text-muted-foreground">วัดว่าข้อความที่ OCR อ่านได้ ต่างจากคำตอบจริง (Expected) กี่ตัวอักษร โดยนับจำนวนการแก้ไขน้อยที่สุด (Levenshtein distance) ได้แก่ แทนที่ (S) ลบ (D) และแทรก (I) แล้วหารด้วยความยาวคำตอบจริง (N)</p>
            <div className="my-2 rounded-md bg-muted px-3 py-2 font-mono">CER = (S + D + I) / N</div>
            <p className="text-muted-foreground">ค่า 0 คือถูกทั้งหมด ยิ่งต่ำยิ่งดี และอาจเกิน 1 ได้ถ้า OCR อ่านเกินมามาก ก่อนคำนวณจะปรับข้อความเป็น Unicode NFC และตัดช่องว่างทั้งหมดออก เพราะภาษาไทยไม่เว้นวรรคระหว่างคำ แต่ Tesseract มักใส่ช่องว่างเพิ่ม (ดู <code>tbr/eval/cer.py</code>)</p></div>
          <div><h3 className="font-semibold">2. Mean CER (โหมด Batch)</h3>
            <p className="text-muted-foreground">ค่าเฉลี่ย CER ของทุกบรรทัดในชุดข้อมูล (หรือในหมวดที่เลือก) ใช้เทียบวิธีปรับกรอบทั้ง 4 แบบ พร้อมแยกรายหมวด</p></div>
          <div><h3 className="font-semibold">3. Accuracy ≈ 1 − CER</h3>
            <p className="text-muted-foreground">แสดงในโหมด Batch เป็นเปอร์เซ็นต์เพื่ออ่านง่าย คำนวณจาก (1 − mean CER) × 100 เป็นค่าประมาณ ไม่ใช่ accuracy แบบจำแนกประเภท</p></div>
          <div><h3 className="font-semibold">4. Latency (ms) และ OCR engine</h3>
            <p className="text-muted-foreground"><b>Tesseract</b> รันบนเครื่อง (local, realtime) ผ่าน pytesseract ส่วน <b>VLM</b> เรียกผ่านคลาวด์ (OpenRouter หรือ api.opentyphoon.ai ถ้าตั้ง TYPHOON_API_KEY) ส่งภาพ crop เป็น base64 ให้โมเดลอ่าน ค่า ms คือเวลา wall-clock ต่อการเรียก 1 ครั้ง (Tesseract = เวลาประมวลผล, VLM = รวมเครือข่าย + คิว + inference) จึงเทียบความเร็วแบบใช้งานจริง ไม่ใช่ความเร็วโมเดลล้วน หมายเหตุ: OpenRouter ไม่มีโมเดล Typhoon จึงใช้ qwen/qwen2.5-vl-72b-instruct (ฐานเดียวกับ Typhoon-OCR) เป็นค่าเริ่มต้น เปลี่ยนได้ด้วย OPENROUTER_OCR_MODEL</p></div>
          <div className="rounded-md border border-amber-200 bg-amber-50 p-3 text-amber-800"><span className="font-semibold">หมายเหตุ:</span> โปรเจกต์นี้ยังไม่ได้ใช้ F1-score, precision/recall หรือ WER ตัวชี้วัดหลักมีแค่ CER (และ accuracy ที่คิดจาก 1 − CER)</div>
        </CardContent></Card>
      <Card><CardHeader><CardTitle className="flex items-center gap-2"><BookOpen className="h-5 w-5" />Annotation — อธิบายคำศัพท์แบบง่าย</CardTitle></CardHeader>
        <CardContent>
          <dl className="space-y-3 text-sm">
            {ANNOTATIONS.map(([k, v]) => (
              <div key={k} className="rounded-md border p-3">
                <dt className="font-semibold">{k}</dt>
                <dd className="text-muted-foreground mt-1">{v}</dd>
              </div>
            ))}
          </dl>
        </CardContent></Card>
    </div>
  );
}
