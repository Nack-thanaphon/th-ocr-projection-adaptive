import { BarChart3, Gauge, Languages, TriangleAlert } from "lucide-react";

import results from "@/lib/research-results.json";

function metric(value: number) {
  return value.toFixed(4);
}

export function ResearchSummary() {
  const cleanProjection = results.heldout.find(
    (row) => row.condition === "clean" && row.detector === "Projection + Adaptive",
  );

  if (!cleanProjection) return null;

  const projectionTime = results.timing_ms.projection_detect + results.timing_ms.adaptive_refine;

  return (
    <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <div>
        <h2 className="flex items-center gap-2 font-semibold">
          <BarChart3 className="h-4 w-4" /> ข้อค้นพบจากงานวิจัย
        </h2>
        <p className="mt-1 text-sm text-slate-500">
          การเลือกภาษา OCR ส่งผลต่อความแม่นยำมากกว่าการขยายกรอบเพียงอย่างเดียว
        </p>
      </div>

      <div className="grid gap-3 md:grid-cols-3">
        <article className="rounded-xl bg-emerald-50 p-4 text-emerald-950">
          <Languages className="mb-3 h-5 w-5 text-emerald-700" />
          <p className="text-xs font-medium text-emerald-700">Projection + Adaptive · clean</p>
          <p className="mt-1 text-lg font-semibold">CER {metric(cleanProjection.tha.cer)} → {metric(cleanProjection.tha_eng.cer)}</p>
          <p className="mt-1 text-xs text-emerald-700">เปลี่ยน OCR จาก tha เป็น tha+eng</p>
        </article>

        <article className="rounded-xl bg-blue-50 p-4 text-blue-950">
          <Gauge className="mb-3 h-5 w-5 text-blue-700" />
          <p className="text-xs font-medium text-blue-700">เวลาตรวจจับต่อบรรทัด</p>
          <p className="mt-1 text-lg font-semibold">{projectionTime.toFixed(2)} ms เทียบ {results.timing_ms.craft_detect.toFixed(2)} ms</p>
          <p className="mt-1 text-xs text-blue-700">Projection + Adaptive เทียบกับ CRAFT</p>
        </article>

        <article className="rounded-xl bg-amber-50 p-4 text-amber-950">
          <TriangleAlert className="mb-3 h-5 w-5 text-amber-700" />
          <p className="text-xs font-medium text-amber-700">ข้อจำกัดของ Projection</p>
          <p className="mt-1 font-semibold">บรรทัดที่อยู่ชิดกันอาจถูกรวมเป็นกรอบเดียว</p>
          <p className="mt-1 text-xs text-amber-700">ควรดูภาพกรอบควบคู่กับค่า CER/WER</p>
        </article>
      </div>

      <details className="rounded-xl border border-slate-200">
        <summary className="cursor-pointer px-4 py-3 text-sm font-semibold">ดูตารางผล held-out และตัวอย่างจุดอ่อน</summary>
        <div className="space-y-4 border-t border-slate-100 p-4">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[850px] text-left text-sm">
              <thead className="border-b border-slate-200 text-xs text-slate-500">
                <tr>
                  <th className="px-2 py-2">ชุดภาพ</th>
                  <th className="px-2 py-2">วิธีหากรอบ</th>
                  <th className="px-2 py-2">tha CER / WER</th>
                  <th className="px-2 py-2">tha+eng CER / WER</th>
                  <th className="px-2 py-2">ผลต่าง CER</th>
                  <th className="px-2 py-2">95% CI</th>
                </tr>
              </thead>
              <tbody>
                {results.heldout.map((row) => (
                  <tr key={`${row.condition}-${row.detector}`} className="border-b border-slate-100 last:border-0">
                    <td className="px-2 py-2 font-medium">{row.condition === "clean" ? "กรอบปกติ" : "กรอบบรรทัดชิด"}</td>
                    <td className="px-2 py-2">{row.detector}</td>
                    <td className="px-2 py-2 font-mono text-xs">{metric(row.tha.cer)} / {metric(row.tha.wer)}</td>
                    <td className="px-2 py-2 font-mono text-xs">{metric(row.tha_eng.cer)} / {metric(row.tha_eng.wer)}</td>
                    <td className="px-2 py-2 font-mono text-xs text-emerald-700">{metric(row.delta_cer)}</td>
                    <td className="px-2 py-2 font-mono text-xs">[{metric(row.ci95[0])}, {metric(row.ci95[1])}]</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="text-xs text-slate-500">{results.source}</p>

          <div className="grid gap-4 lg:grid-cols-[minmax(0,1.2fr)_minmax(280px,0.8fr)]">
            <figure className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50 p-3">
              <img src="/tight-failure.png" alt="ตัวอย่าง Projection รวมข้อความหลายบรรทัดเป็นกรอบเดียว" className="h-auto w-full rounded-lg" />
              <figcaption className="mt-2 text-xs leading-relaxed text-slate-600">
                เมื่อบรรทัดอยู่ชิดกัน Projection อาจมองเป็นช่วงเดียวและรวมหลายบรรทัดไว้ในกรอบเดียว ทำให้ข้อความข้างเคียงปนเข้า OCR
              </figcaption>
            </figure>

            <div className="space-y-2">
              <h3 className="text-sm font-semibold">ทำไม tha+eng จึงช่วย</h3>
              {results.examples.map((example) => (
                <article key={example.expected} className="rounded-lg bg-slate-50 p-3 text-sm">
                  <p><span className="text-slate-500">ข้อความจริง:</span> {example.expected}</p>
                  <p className="mt-1"><span className="text-slate-500">tha:</span> {example.tha}</p>
                  <p className="mt-1 text-emerald-700"><span className="text-slate-500">tha+eng:</span> {example.tha_eng}</p>
                </article>
              ))}
            </div>
          </div>
        </div>
      </details>
    </section>
  );
}
