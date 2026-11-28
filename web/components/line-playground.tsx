"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Download, Loader2, SlidersHorizontal, Trophy } from "lucide-react";
import { toPng } from "html-to-image";

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

type Method = "original" | "symmetric" | "asymmetric" | "adaptive";
type Language = "tha" | "tha+eng";
type BoxSource = "tight" | "craft";
type Box = [number, number, number, number];

type Sample = { index: number; id: string; category: string; text: string };
type EngineResult = { engine: string; hyp: string; ms: number; cer: number | null; wer: number | null; error?: string };
type Result = { method: Method; params: Record<string, number>; box: Box; crop: string; engines: EngineResult[] };
type RunResponse = { base_box: Box; width: number; height: number; image: string | null; results: Result[] };

const METHODS: Method[] = ["original", "symmetric", "asymmetric", "adaptive"];
const SOURCES: BoxSource[] = ["craft", "tight"];
const SOURCE_LABELS: Record<BoxSource, string> = { craft: "CRAFT", tight: "กรอบแคบ (tight)" };
const METHOD_LABELS: Record<Method, string> = {
  original: "กรอบเดิม",
  symmetric: "ขยายเท่ากัน",
  asymmetric: "ขยายบน–ล่างต่างกัน",
  adaptive: "ขยายตามความสูงบรรทัด",
};
const COLORS: Record<Method, string> = {
  original: "#2563eb",
  symmetric: "#0ea5e9",
  asymmetric: "#c026d3",
  adaptive: "#16a34a",
};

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

function Overlay({ src, response }: { src: string; response: RunResponse }) {
  const stroke = Math.max(1, response.width / 700);
  return <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
    <img src={src} alt="บรรทัดข้อความ" className="block max-h-48 w-full object-contain" />
    <svg viewBox={`0 0 ${response.width} ${response.height}`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
      <rect x={response.base_box[0]} y={response.base_box[1]} width={response.base_box[2]} height={response.base_box[3]}
        fill="none" stroke="#ef4444" strokeWidth={stroke} strokeDasharray={`${stroke * 5} ${stroke * 3}`} />
      {response.results.map((result) => <rect key={result.method} x={result.box[0]} y={result.box[1]}
        width={result.box[2]} height={result.box[3]} fill="none" stroke={COLORS[result.method]}
        strokeWidth={stroke} strokeDasharray={result.method === "adaptive" ? undefined : `${stroke * 4} ${stroke * 2}`} />)}
    </svg>
  </div>;
}

export function LinePlayground() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [sampleIndex, setSampleIndex] = useState(0);
  const [image, setImage] = useState("");
  const [groundTruth, setGroundTruth] = useState("");
  const [language, setLanguage] = useState<Language>("tha+eng");
  const [viewSource, setViewSource] = useState<BoxSource>("craft");
  const [r, setR] = useState(0.1);
  const [rt, setRt] = useState(0.2);
  const [rb, setRb] = useState(0.1);
  const [alpha, setAlpha] = useState(0.3);
  const [responses, setResponses] = useState<Partial<Record<BoxSource, RunResponse>>>({});
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const sequence = useRef(0);
  const captureRef = useRef<HTMLDivElement>(null);
  const response = responses[viewSource] ?? null;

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
    setResponses({});
    try {
      for (const source of SOURCES) {
        setProgress(`กำลัง OCR กรอบ ${SOURCE_LABELS[source]}…`);
        const body = new FormData();
        body.append("sample_index", String(sampleIndex));
        body.append("compare", "true");
        body.append("r", String(r));
        body.append("rt", String(rt));
        body.append("rb", String(rb));
        body.append("alpha", String(alpha));
        body.append("lang", language);
        body.append("gt", groundTruth);
        body.append("box_source", source);
        const result = await fetch("/api/run", { method: "POST", body });
        if (!result.ok) throw new Error(await result.text());
        const parsed = parseRunResponse(await result.json());
        if (current !== sequence.current) return;
        setResponses((previous) => ({ ...previous, [source]: parsed }));
      }
    } catch (cause) {
      if (current === sequence.current) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (current === sequence.current) { setBusy(false); setProgress(""); }
    }
  }, [alpha, groundTruth, language, r, rb, rt, sampleIndex, samples.length]);

  useEffect(() => {
    const timer = window.setTimeout(() => void run(), 350);
    return () => window.clearTimeout(timer);
  }, [run]);

  const rows = SOURCES.flatMap((source) => (responses[source]?.results ?? []).map((result) => ({ source, result })));

  const bestCer = useMemo(() => {
    const values = rows.flatMap(({ result }) => result.engines.map((engine) => engine.cer))
      .filter((value): value is number => value !== null);
    return values.length ? Math.min(...values) : null;
  }, [rows]);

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

  const slider = (label: string, value: number, update: (next: number) => void, max: number) =>
    <label className="space-y-2 text-xs font-medium text-slate-500">
      <span className="flex justify-between gap-3"><span>{label}</span><span className="font-mono text-slate-800">{value.toFixed(2)}</span></span>
      <input className="block w-full accent-blue-600" type="range" min="0" max={max} step="0.01" value={value}
        onChange={(event) => update(Number(event.target.value))} />
    </label>;

  return <div className="space-y-4">
    <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div><h2 className="font-semibold">ชุดข้อมูลบรรทัด — เปรียบเทียบกรอบ 4 วิธี</h2>
          <p className="mt-1 text-sm text-slate-500">เลือกบรรทัด → ดูผล OCR ของกรอบ CRAFT และกรอบแคบ → เทียบข้อความที่ Tesseract อ่านได้ (วัดผลด้วย CER/WER)</p></div>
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
        <div className="grid gap-4 border-t border-slate-100 p-3 md:grid-cols-2 xl:grid-cols-5">
          {slider("ขยายกรอบเท่ากัน", r, setR, 0.6)}
          {slider("ขยายขอบบน", rt, setRt, 0.8)}
          {slider("ขยายขอบล่าง", rb, setRb, 0.8)}
          {slider("ขยายตามความสูง (α)", alpha, setAlpha, 1)}
          <div className="space-y-2 text-xs font-medium text-slate-500">
            <span>แหล่งกรอบสำหรับภาพด้านล่าง</span>
            <Select value={viewSource} onValueChange={(value) => setViewSource(value as BoxSource)}>
              <SelectTrigger className="h-9 w-full rounded-lg border-slate-200 text-sm"><SelectValue /></SelectTrigger>
              <SelectContent><SelectItem value="craft">CRAFT</SelectItem><SelectItem value="tight">กรอบแคบ (tight)</SelectItem></SelectContent>
            </Select>
          </div>
        </div>
      </details>
      <label className="mt-3 block space-y-1.5 text-xs font-medium text-slate-500">ข้อความที่ถูกต้อง (ใช้คำนวณ CER/WER)
        <textarea className="block min-h-16 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-800" value={groundTruth} onChange={(event) => setGroundTruth(event.target.value)} placeholder="กรอกข้อความที่ถูกต้อง" />
      </label>
    </section>

    {error && <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700"><AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /><pre className="whitespace-pre-wrap">{error}</pre></div>}
    {!response && !busy && <div className="flex min-h-40 items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white text-sm text-slate-400">กำลังโหลดชุดข้อมูลบรรทัด…</div>}

    {rows.length > 0 && <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
      <div className="border-b border-slate-100 px-4 py-3"><h2 className="font-semibold">ผล OCR · {language}</h2></div>
      <div className="overflow-x-auto"><table className="w-full min-w-[1000px] text-left text-sm"><thead className="bg-slate-50 text-xs text-slate-500"><tr><th className="px-4 py-3">กรอบเริ่มต้น</th><th className="px-4 py-3">วิธี</th><th className="px-4 py-3">พารามิเตอร์</th><th className="px-4 py-3">กรอบ (x,y,w,h)</th><th className="px-4 py-3 text-right">CER</th><th className="px-4 py-3 text-right">WER</th><th className="px-4 py-3 text-right">เวลา</th><th className="px-4 py-3">ข้อความที่อ่านได้</th></tr></thead>
        <tbody>{rows.map(({ source, result }) => { const engine = result.engines[0]; const best = engine?.cer !== null && engine?.cer === bestCer; return <tr key={`${source}-${result.method}`} className={`border-t border-slate-100 ${best ? "bg-emerald-50" : ""}`}><td className="px-4 py-3 font-medium text-slate-600">{SOURCE_LABELS[source]}</td><td className="px-4 py-3 font-medium"><span className="inline-flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: COLORS[result.method] }} />{METHOD_LABELS[result.method]}{best && <Trophy className="h-4 w-4 text-emerald-600" />}</span></td><td className="px-4 py-3 font-mono text-xs">{Object.entries(result.params).map(([key, value]) => `${key}=${value}`).join(", ") || "–"}</td><td className="px-4 py-3 font-mono text-xs">{result.box.join(",")}</td><td className="px-4 py-3 text-right font-mono">{engine?.cer?.toFixed(3) ?? "–"}</td><td className="px-4 py-3 text-right font-mono">{engine?.wer?.toFixed(3) ?? "–"}</td><td className="px-4 py-3 text-right font-mono text-xs">{engine ? `${engine.ms.toFixed(1)} ms` : "–"}</td><td className="max-w-lg px-4 py-3">{engine?.error ? <span className="text-red-600">{engine.error}</span> : engine?.hyp || <span className="italic text-slate-400">ไม่พบข้อความ</span>}</td></tr>; })}</tbody></table></div>
    </section>}

    {response && image && <div ref={captureRef} className="space-y-4 bg-[#f3f5f8]">
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3"><h2 className="font-semibold">กรอบเปรียบเทียบ 4 วิธี · กรอบเริ่มต้น {SOURCE_LABELS[viewSource]}</h2>
          <button onClick={() => void saveImage()} disabled={saving} className="inline-flex h-9 items-center gap-2 whitespace-nowrap rounded-lg bg-slate-900 px-4 text-sm font-medium text-white disabled:opacity-50">{saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}บันทึกรูปภาพ</button></div>
        <Overlay src={response.image ?? image} response={response} />
        <div className="mt-3 flex flex-wrap gap-3 text-xs text-slate-500"><span>เส้นประแดง = กรอบตั้งต้น</span>{METHODS.map((method) => <span key={method} className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: COLORS[method] }} />{METHOD_LABELS[method]}</span>)}</div>
      </section>
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">{response.results.map((result) => { const engine = result.engines[0]; const best = engine?.cer !== null && engine?.cer === bestCer; return <article key={result.method} className={`rounded-2xl border bg-white p-4 shadow-sm ${best ? "border-emerald-500 ring-1 ring-emerald-500" : "border-slate-200"}`}><div className="flex items-center justify-between gap-2"><h3 className="flex items-center gap-2 font-semibold"><span className="h-3 w-3 rounded-full" style={{ background: COLORS[result.method] }} />{METHOD_LABELS[result.method]}</h3>{best && <span className="rounded bg-emerald-50 px-2 py-1 text-xs text-emerald-700">ดีที่สุด</span>}</div><div className="mt-3 rounded-lg border bg-slate-50 p-2"><img src={result.crop} alt={`ผล ${METHOD_LABELS[result.method]}`} className="max-h-24 w-full object-contain" /></div><p className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-sm">{engine?.hyp || "(ว่าง)"}</p></article>; })}</div>
    </div>}
  </div>;
}
