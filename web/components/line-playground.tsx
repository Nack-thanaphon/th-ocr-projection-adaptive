"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Download, Loader2, SlidersHorizontal, Trophy } from "lucide-react";
import { toPng } from "html-to-image";

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

type Method = "original" | "symmetric" | "asymmetric" | "adaptive";
type Language = "tha" | "tha+eng";
type Box = [number, number, number, number];

type Sample = { index: number; id: string; category: string; text: string };
type EngineResult = { engine: string; hyp: string; ms: number; cer: number | null; wer: number | null; error?: string };
type Result = { method: Method; params: Record<string, number>; box: Box; crop: string; engines: EngineResult[] };
type RunResponse = { base_box: Box; width: number; height: number; image: string | null; results: Result[] };

const METHODS: Method[] = ["original", "symmetric", "asymmetric", "adaptive"];
const COLORS = { craft: "#2563eb", projection: "#16a34a" };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isBox(value: unknown): value is Box {
  return Array.isArray(value) && value.length === 4 && value.every((part) => typeof part === "number");
}

function parseRunResponse(value: unknown): RunResponse {
  if (!isRecord(value) || !isBox(value.base_box) || typeof value.width !== "number" ||
      typeof value.height !== "number" || !(typeof value.image === "string" || value.image === null) ||
      !Array.isArray(value.results)) throw new Error("รูปแบบผลเปรียบเทียบบรรทัดไม่ถูกต้อง");
  const results = value.results.map((entry): Result => {
    if (!isRecord(entry) || !METHODS.includes(entry.method as Method) || !isBox(entry.box) ||
        typeof entry.crop !== "string" || !isRecord(entry.params) || !Array.isArray(entry.engines)) {
      throw new Error("รูปแบบผล OCR ไม่ถูกต้อง");
    }
    const engines = entry.engines.map((engine): EngineResult => {
      if (!isRecord(engine) || typeof engine.engine !== "string" || typeof engine.hyp !== "string" ||
          typeof engine.ms !== "number" || !(typeof engine.cer === "number" || engine.cer === null) ||
          !(typeof engine.wer === "number" || engine.wer === null) ||
          !(engine.error === undefined || typeof engine.error === "string")) {
        throw new Error("รูปแบบผล Tesseract ไม่ถูกต้อง");
      }
      return { engine: engine.engine, hyp: engine.hyp, ms: engine.ms, cer: engine.cer, wer: engine.wer,
        ...(typeof engine.error === "string" ? { error: engine.error } : {}) };
    });
    return { method: entry.method as Method, params: entry.params as Record<string, number>, box: entry.box,
      crop: entry.crop, engines };
  });
  return { base_box: value.base_box, width: value.width, height: value.height, image: value.image, results };
}

/* Draws the two boxes compared in this view: CRAFT (as detected) and Projection + Adaptive. */
function Overlay({ src, width, height, craftBox, projectionBox }: {
  src: string; width: number; height: number; craftBox: Box; projectionBox: Box;
}) {
  const stroke = Math.max(1, width / 700);
  return <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
    <img src={src} alt="บรรทัดข้อความ" className="block max-h-48 w-full object-contain" />
    <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
      <rect x={craftBox[0]} y={craftBox[1]} width={craftBox[2]} height={craftBox[3]}
        fill="none" stroke={COLORS.craft} strokeWidth={stroke} />
      <rect x={projectionBox[0]} y={projectionBox[1]} width={projectionBox[2]} height={projectionBox[3]}
        fill="none" stroke={COLORS.projection} strokeWidth={stroke} strokeDasharray={`${stroke * 4} ${stroke * 2}`} />
    </svg>
  </div>;
}

export function LinePlayground() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [sampleIndex, setSampleIndex] = useState(0);
  const [image, setImage] = useState("");
  const [groundTruth, setGroundTruth] = useState("");
  const [language, setLanguage] = useState<Language>("tha+eng");
  const [alpha, setAlpha] = useState(0.3);
  const [craftRun, setCraftRun] = useState<RunResponse | null>(null);
  const [tightRun, setTightRun] = useState<RunResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const sequence = useRef(0);
  const captureRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetch("/api/samples").then(async (result) => {
      if (!result.ok) throw new Error("โหลดชุดข้อมูลบรรทัดไม่สำเร็จ");
      const value: unknown = await result.json();
      if (!Array.isArray(value)) throw new Error("รูปแบบชุดข้อมูลไม่ถูกต้อง");
      setSamples(value as Sample[]);
    }).catch((cause: unknown) => setError(cause instanceof Error ? cause.message : String(cause)));
  }, []);

  useEffect(() => {
    if (!samples.length) return;
    fetch(`/api/samples/${sampleIndex}`).then(async (result) => {
      if (!result.ok) throw new Error("โหลดบรรทัดตัวอย่างไม่สำเร็จ");
      const value: unknown = await result.json();
      if (!isRecord(value) || typeof value.image !== "string" || typeof value.gt !== "string") {
        throw new Error("รูปแบบบรรทัดตัวอย่างไม่ถูกต้อง");
      }
      setImage(value.image);
      setGroundTruth(value.gt);
    }).catch((cause: unknown) => setError(cause instanceof Error ? cause.message : String(cause)));
  }, [sampleIndex, samples.length]);

  const run = useCallback(async () => {
    if (!samples.length) return;
    const current = ++sequence.current;
    setBusy(true);
    setError("");
    setCraftRun(null);
    setTightRun(null);
    try {
      for (const source of ["craft", "tight"] as const) {
        setProgress(source === "craft" ? "กำลัง OCR กรอบ CRAFT…" : "กำลัง OCR กรอบ Projection + Adaptive…");
        const body = new FormData();
        body.append("sample_index", String(sampleIndex));
        body.append("compare", "true");
        body.append("alpha", String(alpha));
        body.append("lang", language);
        body.append("gt", groundTruth);
        body.append("box_source", source);
        const result = await fetch("/api/run", { method: "POST", body });
        if (!result.ok) throw new Error(await result.text());
        const parsed = parseRunResponse(await result.json());
        if (current !== sequence.current) return;
        if (source === "craft") setCraftRun(parsed);
        else setTightRun(parsed);
      }
    } catch (cause) {
      if (current === sequence.current) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (current === sequence.current) { setBusy(false); setProgress(""); }
    }
  }, [alpha, groundTruth, language, sampleIndex, samples.length]);

  useEffect(() => {
    const timer = window.setTimeout(() => void run(), 350);
    return () => window.clearTimeout(timer);
  }, [run]);

  /* CRAFT is shown as detected (no adjustment). Projection + Adaptive is the adaptive method on the projection (tight) box. */
  const craftResult = craftRun?.results.find((result) => result.method === "original") ?? null;
  const projectionResult = tightRun?.results.find((result) => result.method === "adaptive") ?? null;
  const rows: { key: "craft" | "projection"; label: string; sub: string; result: Result }[] = [];
  if (craftResult) rows.push({ key: "craft", label: "CRAFT", sub: "กรอบเดิม (ไม่ปรับ)", result: craftResult });
  if (projectionResult) rows.push({ key: "projection", label: "Projection + Adaptive", sub: `α=${alpha.toFixed(2)}`, result: projectionResult });

  const bestCer = useMemo(() => {
    const values = rows.flatMap((row) => row.result.engines.map((engine) => engine.cer))
      .filter((value): value is number => value !== null);
    return values.length ? Math.min(...values) : null;
  }, [rows]);

  const layoutRun = tightRun ?? craftRun;

  async function saveImage() {
    if (!captureRef.current) return;
    setSaving(true);
    try {
      const dataUrl = await toPng(captureRef.current, { pixelRatio: 2, backgroundColor: "#ffffff" });
      const link = document.createElement("a");
      link.download = `tbr-line-${samples[sampleIndex]?.id ?? sampleIndex}.png`;
      link.href = dataUrl;
      link.click();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setSaving(false);
    }
  }

  return <div className="space-y-4">
    <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div><h2 className="font-semibold">CRAFT เทียบกับ Projection + Adaptive</h2>
          <p className="mt-1 text-sm text-slate-500">เลือกบรรทัด → ดูกรอบ CRAFT กับ Projection + Adaptive → เทียบข้อความที่ Tesseract อ่านได้ (วัดผลด้วย CER/WER)</p></div>
        <span className="inline-flex items-center gap-2 text-sm text-slate-500">{busy ? <><Loader2 className="h-4 w-4 animate-spin" />{progress || "กำลัง OCR…"}</> : <><CheckCircle2 className="h-4 w-4 text-emerald-600" />พร้อมใช้งาน</>}</span>
      </div>
      <div className="grid gap-3 xl:grid-cols-[minmax(280px,1fr)_auto] xl:items-end">
        <div className="space-y-1.5 text-xs font-medium text-slate-500">
          <span>เลือกบรรทัดตัวอย่าง ({samples.length} บรรทัด)</span>
          <Select value={String(sampleIndex)} onValueChange={(value) => setSampleIndex(Number(value))} disabled={!samples.length}>
            <SelectTrigger className="mt-1 h-11 w-full rounded-lg border-slate-200 text-sm"><SelectValue placeholder="กำลังโหลดบรรทัด…" /></SelectTrigger>
            <SelectContent>{samples.map((sample) => <SelectItem key={sample.index} value={String(sample.index)}>{sample.id} · {sample.text}</SelectItem>)}</SelectContent>
          </Select>
        </div>
        <div className="space-y-1.5 text-xs font-medium text-slate-500">
          <span>ภาษา OCR</span>
          <Select value={language} onValueChange={(value) => setLanguage(value as Language)}>
            <SelectTrigger className="mt-1 h-11 w-full rounded-lg border-slate-200 text-sm xl:w-48"><SelectValue /></SelectTrigger>
            <SelectContent><SelectItem value="tha+eng">ไทย + อังกฤษ</SelectItem><SelectItem value="tha">ไทยเท่านั้น</SelectItem></SelectContent>
          </Select>
        </div>
      </div>
      <details className="mt-3 rounded-lg border border-slate-200">
        <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-sm font-medium text-slate-700"><SlidersHorizontal className="h-4 w-4" />ตัวเลือกขั้นสูง</summary>
        <div className="border-t border-slate-100 p-3">
          <label className="block max-w-md space-y-2 text-xs font-medium text-slate-500">
            <span className="flex justify-between gap-3"><span>ระยะขยายกรอบตามความสูงบรรทัด (Adaptive α)</span><span className="font-mono text-slate-800">{alpha.toFixed(2)}</span></span>
            <input className="block w-full accent-blue-600" type="range" min="0.05" max="0.6" step="0.05" value={alpha} onChange={(event) => setAlpha(Number(event.target.value))} />
          </label>
        </div>
      </details>
      <label className="mt-3 block space-y-1.5 text-xs font-medium text-slate-500">ข้อความที่ถูกต้อง (ใช้คำนวณ CER/WER)
        <textarea className="block min-h-16 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-800" value={groundTruth} onChange={(event) => setGroundTruth(event.target.value)} placeholder="กรอกข้อความที่ถูกต้อง" />
      </label>
    </section>

    {error && <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700"><AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /><pre className="whitespace-pre-wrap">{error}</pre></div>}
    {rows.length === 0 && !busy && <div className="flex min-h-40 items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white text-sm text-slate-400">กำลังโหลดชุดข้อมูลบรรทัด…</div>}

    {rows.length > 0 && <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
      <div className="border-b border-slate-100 px-4 py-3"><h2 className="font-semibold">ผล OCR · {language}</h2></div>
      <div className="overflow-x-auto"><table className="w-full min-w-[900px] text-left text-sm"><thead className="bg-slate-50 text-xs text-slate-500"><tr><th className="px-4 py-3">วิธีตรวจจับกรอบ</th><th className="px-4 py-3">พารามิเตอร์</th><th className="px-4 py-3">กรอบ (x,y,w,h)</th><th className="px-4 py-3 text-right">CER</th><th className="px-4 py-3 text-right">WER</th><th className="px-4 py-3 text-right">เวลา</th><th className="px-4 py-3">ข้อความที่อ่านได้</th></tr></thead>
        <tbody>{rows.map((row) => { const engine = row.result.engines[0]; const best = engine?.cer !== null && engine?.cer === bestCer; return <tr key={row.key} className={`border-t border-slate-100 ${best ? "bg-emerald-50" : ""}`}><td className="px-4 py-3 font-medium"><span className="inline-flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: COLORS[row.key as "craft" | "projection"] }} />{row.label} <span className="text-xs font-normal text-slate-500">· {row.sub}</span>{best && <Trophy className="h-4 w-4 text-emerald-600" />}</span></td><td className="px-4 py-3 font-mono text-xs">{Object.entries(row.result.params).map(([key, value]) => `${key}=${value}`).join(", ") || "–"}</td><td className="px-4 py-3 font-mono text-xs">{row.result.box.join(",")}</td><td className="px-4 py-3 text-right font-mono">{engine?.cer?.toFixed(3) ?? "–"}</td><td className="px-4 py-3 text-right font-mono">{engine?.wer?.toFixed(3) ?? "–"}</td><td className="px-4 py-3 text-right font-mono text-xs">{engine ? `${engine.ms.toFixed(1)} ms` : "–"}</td><td className="max-w-lg px-4 py-3">{engine?.error ? <span className="text-red-600">{engine.error}</span> : engine?.hyp || <span className="italic text-slate-400">ไม่พบข้อความ</span>}</td></tr>; })}</tbody></table></div>
    </section>}

    {rows.length > 0 && layoutRun && image && <div ref={captureRef} className="space-y-4 bg-[#f3f5f8]">
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3"><h2 className="font-semibold">กรอบบรรทัด</h2>
          <button onClick={() => void saveImage()} disabled={saving} className="inline-flex h-9 items-center gap-2 whitespace-nowrap rounded-lg bg-slate-900 px-4 text-sm font-medium text-white disabled:opacity-50">{saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}บันทึกรูปภาพ</button></div>
        <Overlay src={layoutRun.image ?? image} width={layoutRun.width} height={layoutRun.height}
          craftBox={craftResult?.box ?? layoutRun.base_box} projectionBox={projectionResult?.box ?? layoutRun.base_box} />
        <div className="mt-3 flex flex-wrap gap-3 text-xs text-slate-500">
          <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: COLORS.craft }} />CRAFT (เส้นทึบ)</span>
          <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: COLORS.projection }} />Projection + Adaptive (เส้นประ)</span>
        </div>
      </section>
      <div className="grid gap-3 md:grid-cols-2">{rows.map((row) => { const engine = row.result.engines[0]; const best = engine?.cer !== null && engine?.cer === bestCer; return <article key={row.key} className={`rounded-2xl border bg-white p-4 shadow-sm ${best ? "border-emerald-500 ring-1 ring-emerald-500" : "border-slate-200"}`}><div className="flex items-center justify-between gap-2"><h3 className="flex items-center gap-2 font-semibold"><span className="h-3 w-3 rounded-full" style={{ background: COLORS[row.key as "craft" | "projection"] }} />{row.label}</h3>{best && <span className="rounded bg-emerald-50 px-2 py-1 text-xs text-emerald-700">ดีที่สุด</span>}</div><div className="mt-3 rounded-lg border bg-slate-50 p-2"><img src={row.result.crop} alt={`ผล ${row.label}`} className="max-h-24 w-full object-contain" /></div><p className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-sm">{engine?.hyp || "(ว่าง)"}</p></article>; })}</div>
    </div>}
  </div>;
}
