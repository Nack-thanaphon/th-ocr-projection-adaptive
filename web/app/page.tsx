"use client";

import { useEffect, useMemo, useState } from "react";
import { AlertCircle, CheckCircle2, Database, FileImage, FileText, Loader2, Minus, Plus, RotateCcw, ScanText, SlidersHorizontal, Upload } from "lucide-react";

import { ResearchSummary } from "@/components/research-summary";

type OcrRow = { text: string; ms: number; error?: string };
type OcrRun = { rows: OcrRow[]; total_ms: number; mean_ms: number; error: string | null };
type Language = "tha" | "tha+eng";
type Detector = { label: string; boxes: number[][]; ms: number; error: string | null; ocr: Partial<Record<Language, OcrRun>> };
type GroundTruth = { label: string; boxes: number[][] };
type CompareResult = { image: string; width: number; height: number; name: string; ground_truth: GroundTruth; craft: Detector; projection_adaptive: Detector };
type DatasetItem = { id: string; split: "train" | "test"; annotation_count: number };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseOcrRun(value: unknown): OcrRun {
  if (!isRecord(value) || !Array.isArray(value.rows) || typeof value.total_ms !== "number" ||
      typeof value.mean_ms !== "number" || !(typeof value.error === "string" || value.error === null)) {
    throw new Error("รูปแบบผล OCR ไม่ถูกต้อง");
  }
  const rows = value.rows.map((row): OcrRow => {
    if (!isRecord(row) || typeof row.text !== "string" || typeof row.ms !== "number" ||
        !(row.error === undefined || typeof row.error === "string")) throw new Error("รูปแบบผล OCR ต่อกล่องไม่ถูกต้อง");
    return { text: row.text, ms: row.ms, ...(typeof row.error === "string" ? { error: row.error } : {}) };
  });
  return { rows, total_ms: value.total_ms, mean_ms: value.mean_ms, error: value.error };
}

function parseDetector(value: unknown): Detector {
  if (!isRecord(value) || typeof value.label !== "string" || typeof value.ms !== "number" ||
      !(typeof value.error === "string" || value.error === null) || !Array.isArray(value.boxes)) {
    throw new Error("รูปแบบผลตรวจจับกรอบไม่ถูกต้อง");
  }
  const boxes = value.boxes.map((box): number[] => {
    if (!Array.isArray(box) || box.length !== 4 || !box.every((coordinate) => typeof coordinate === "number")) {
      throw new Error("พิกัดกรอบข้อความไม่ถูกต้อง");
    }
    return box;
  });
  const ocr: Partial<Record<Language, OcrRun>> = {};
  if (isRecord(value.ocr)) {
    if (value.ocr.tha !== undefined) ocr.tha = parseOcrRun(value.ocr.tha);
    if (value.ocr["tha+eng"] !== undefined) ocr["tha+eng"] = parseOcrRun(value.ocr["tha+eng"]);
  }
  return { label: value.label, boxes, ms: value.ms, error: value.error, ocr };
}

function parseCompareResult(value: unknown): CompareResult {
  if (!isRecord(value) || typeof value.image !== "string" || typeof value.width !== "number" ||
      typeof value.height !== "number" || typeof value.name !== "string" || !isRecord(value.ground_truth) ||
      typeof value.ground_truth.label !== "string" || !Array.isArray(value.ground_truth.boxes)) {
    throw new Error("รูปแบบผลเปรียบเทียบไม่ถูกต้อง");
  }
  const groundTruthBoxes = value.ground_truth.boxes.map((box): number[] => {
    if (!Array.isArray(box) || box.length !== 4 || !box.every((coordinate) => typeof coordinate === "number")) {
      throw new Error("พิกัดกรอบเฉลยไม่ถูกต้อง");
    }
    return box;
  });
  return { image: value.image, width: value.width, height: value.height, name: value.name,
    ground_truth: { label: value.ground_truth.label, boxes: groundTruthBoxes },
    craft: parseDetector(value.craft), projection_adaptive: parseDetector(value.projection_adaptive) };
}

const COLORS = { craft: "#2563eb", projection: "#16a34a" };

function DocumentPreview({ data, showCraft, showProjection, showGroundTruth }: { data: CompareResult; showCraft: boolean; showProjection: boolean; showGroundTruth: boolean }) {
  const [zoom, setZoom] = useState(1);
  const stroke = Math.max(4, data.width / 350) / zoom;
  const clamp = (value: number) => Math.min(5, Math.max(1, Number(value.toFixed(2))));
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs text-slate-500">ซูมได้ {zoom.toFixed(2)}× · ลากในภาพเพื่อเลื่อนดู</span>
        <div className="flex items-center gap-1">
          <button type="button" onClick={() => setZoom((value) => clamp(value - 0.25))} disabled={zoom <= 1} className="rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-50 disabled:opacity-40" aria-label="ซูมออก"><Minus className="h-4 w-4" /></button>
          <span className="w-14 text-center text-sm font-medium tabular-nums">{Math.round(zoom * 100)}%</span>
          <button type="button" onClick={() => setZoom((value) => clamp(value + 0.25))} disabled={zoom >= 5} className="rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-50 disabled:opacity-40" aria-label="ซูมเข้า"><Plus className="h-4 w-4" /></button>
          <button type="button" onClick={() => setZoom(1)} disabled={zoom === 1} className="ml-1 rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-50 disabled:opacity-40" aria-label="รีเซ็ตการซูม"><RotateCcw className="h-4 w-4" /></button>
        </div>
      </div>
      <div className="max-h-[70vh] overflow-auto rounded-xl border border-slate-200 bg-slate-100">
        <div className="relative w-fit" style={{ width: `${zoom * 100}%` }}>
          <img src={data.image} alt="เอกสารที่อัปโหลด" className="block w-full" />
          <svg viewBox={`0 0 ${data.width} ${data.height}`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
            {showGroundTruth && data.ground_truth.boxes.map(([x, y, w, h], i) => <rect key={`g-${i}`} x={x} y={y} width={w} height={h} fill="none" stroke="#f59e0b" strokeWidth={stroke} strokeDasharray={`${stroke * 1.5} ${stroke * 1.5}`} />)}
            {showCraft && data.craft.boxes.map(([x, y, w, h], i) => <rect key={`c-${i}`} x={x} y={y} width={w} height={h} fill="none" stroke={COLORS.craft} strokeWidth={stroke} />)}
            {showProjection && data.projection_adaptive.boxes.map(([x, y, w, h], i) => <rect key={`p-${i}`} x={x} y={y} width={w} height={h} fill="none" stroke={COLORS.projection} strokeWidth={stroke} strokeDasharray={`${stroke * 3} ${stroke * 1.5}`} />)}
          </svg>
        </div>
      </div>
    </div>
  );
}

function MethodResults({ detector, title, color, busy }: { detector: Detector; title: string; color: string; busy: boolean }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3">
        <h3 className="flex items-center gap-2 font-semibold"><span className="h-3 w-3 rounded-sm" style={{ background: color }} />{title}</h3>
        <div className="flex flex-wrap gap-2 text-xs text-slate-600">
          <span className="rounded-md bg-slate-100 px-2 py-1">{detector.boxes.length} กล่อง</span>
          <span className="rounded-md bg-slate-100 px-2 py-1">ตรวจจับ {detector.ms.toFixed(1)} ms</span>
        </div>
      </div>
      {detector.error && <p className="m-4 rounded-lg bg-amber-50 p-3 text-sm text-amber-800">{detector.error}</p>}
      <div className="grid gap-3 p-4 md:grid-cols-2">
        {(["tha", "tha+eng"] as const).map((language) => {
          const run = detector.ocr[language];
          const recognized = run?.rows.filter((row) => row.text).length ?? 0;
          return <div key={language} className="rounded-lg bg-slate-50 p-3">
            <div className="flex items-center justify-between gap-2"><h4 className="font-medium">Tesseract · {language}</h4><span className="text-xs text-slate-500">{run ? `OCR ${run.total_ms.toFixed(0)} ms · เฉลี่ย ${run.mean_ms.toFixed(1)} ms/กล่อง` : busy ? "กำลังอ่าน…" : "ยังไม่เริ่มอ่าน"}</span></div>
            {run?.error && <p className="mt-2 text-xs text-amber-700">บางกล่อง OCR ไม่สำเร็จ ({run.error})</p>}
            {run && <><p className="mt-1 text-xs text-slate-500">อ่านข้อความได้ {recognized}/{run.rows.length} กล่อง</p>
            <details className="mt-2">
              <summary className="cursor-pointer text-sm font-medium text-blue-700">ดูข้อความแยกตามกล่อง</summary>
              <div className="mt-2 max-h-72 space-y-1 overflow-y-auto">
                {run.rows.map((row, i) => <div key={i} className="grid grid-cols-[2rem_1fr] gap-2 rounded bg-white px-2 py-1.5 text-sm"><span className="font-mono text-xs text-slate-400">{i + 1}</span><span className="break-words">{row.error ? <span className="text-amber-700">อ่านไม่สำเร็จ ({row.error})</span> : row.text || <span className="italic text-slate-400">ไม่พบข้อความ</span>}</span></div>)}
                {!run.rows.length && <p className="text-sm text-slate-400">ไม่มีกรอบให้ OCR</p>}
              </div>
            </details></>}
          </div>;
        })}
      </div>
    </section>
  );
}

export default function Page() {
  const [source, setSource] = useState<"dataset" | "manual">("dataset");
  const [datasetItems, setDatasetItems] = useState<DatasetItem[]>([]);
  const [datasetSelection, setDatasetSelection] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [pageCount, setPageCount] = useState(1);
  const [pageIndex, setPageIndex] = useState(0);
  const [alpha, setAlpha] = useState(0.3);
  const [result, setResult] = useState<CompareResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [showCraft, setShowCraft] = useState(true);
  const [showProjection, setShowProjection] = useState(true);
  const [showGroundTruth, setShowGroundTruth] = useState(true);

  const selectedDataset = useMemo(() => datasetItems.find((item) => `${item.split}:${item.id}` === datasetSelection) ?? null,
    [datasetItems, datasetSelection]);

  useEffect(() => {
    fetch("/api/page/dataset").then(async (response) => {
      if (!response.ok) throw new Error("โหลดรายการ Dataset ไม่สำเร็จ");
      const value: unknown = await response.json();
      if (!Array.isArray(value)) throw new Error("รูปแบบรายการ Dataset ไม่ถูกต้อง");
      const items = value.filter((item): item is DatasetItem => isRecord(item) && typeof item.id === "string" &&
        (item.split === "train" || item.split === "test") && typeof item.annotation_count === "number");
      setDatasetItems(items);
      if (items[0]) setDatasetSelection(`${items[0].split}:${items[0].id}`);
    }).catch((cause: unknown) => setError(cause instanceof Error ? cause.message : String(cause)));
  }, []);

  async function selectFile(nextFile: File | null) {
    setFile(nextFile); setResult(null); setError(""); setPageCount(1); setPageIndex(0);
    if (!nextFile?.name.toLowerCase().endsWith(".pdf")) return;
    const infoBody = new FormData(); infoBody.append("file", nextFile);
    try {
      const response = await fetch("/api/page/pdf-info", { method: "POST", body: infoBody });
      if (!response.ok) throw new Error("อ่านจำนวนหน้าใน PDF ไม่สำเร็จ");
      const data: unknown = await response.json();
      if (!isRecord(data) || typeof data.page_count !== "number" || data.page_count < 1) throw new Error("ไฟล์ PDF ไม่มีหน้าที่อ่านได้");
      setPageCount(data.page_count);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "อ่านไฟล์ PDF ไม่สำเร็จ"); }
  }

  async function compare() {
    if (source === "manual" && !file) return;
    if (source === "dataset" && !selectedDataset) return;
    setBusy(true); setError(""); setResult(null);
    try {
      const compareBody = new FormData();
      compareBody.append("alpha", String(alpha)); compareBody.append("page_index", String(pageIndex));
      if (source === "manual" && file) compareBody.append("file", file);
      if (source === "dataset" && selectedDataset) {
        compareBody.append("dataset_split", selectedDataset.split);
        compareBody.append("dataset_id", selectedDataset.id);
      }
      const compareResponse = await fetch("/api/page/compare", { method: "POST", body: compareBody });
      if (!compareResponse.ok) throw new Error(await compareResponse.text());
      const comparePayload: unknown = await compareResponse.json();
      const detected = parseCompareResult(comparePayload);
      setResult(detected);
      for (const [method, detector] of [["craft", detected.craft], ["projection_adaptive", detected.projection_adaptive]] as const) {
        for (const language of ["tha", "tha+eng"] as const) {
          setProgress(`กำลังอ่าน OCR ${detector.label} · ${language}`);
          const ocrBody = new FormData();
          if (source === "manual" && file) ocrBody.append("file", file);
          if (source === "dataset" && selectedDataset) {
            ocrBody.append("dataset_split", selectedDataset.split);
            ocrBody.append("dataset_id", selectedDataset.id);
          }
          ocrBody.append("boxes", JSON.stringify(detector.boxes));
          ocrBody.append("language", language);
          ocrBody.append("page_index", String(pageIndex));
          const ocrResponse = await fetch("/api/page/ocr", { method: "POST", body: ocrBody });
          if (!ocrResponse.ok) throw new Error(await ocrResponse.text());
          const ocrPayload: unknown = await ocrResponse.json();
          const ocr = parseOcrRun(ocrPayload);
          setResult((current) => current ? {
            ...current,
            [method]: { ...current[method], ocr: { ...current[method].ocr, [language]: ocr } },
          } : current);
        }
      }
    } catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setBusy(false); setProgress(""); }
  }

  return (
    <main className="min-h-screen bg-[#f3f5f8] text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-[1500px] items-center justify-between gap-4 px-4 py-4 md:px-7">
          <div className="flex items-center gap-3"><span className="rounded-xl bg-slate-900 p-2 text-white"><ScanText className="h-5 w-5" /></span><div><h1 className="text-lg font-semibold">TBR Playground</h1><p className="text-xs text-slate-500">เปรียบเทียบกรอบข้อความไทยแบบบรรทัดและเอกสาร</p></div></div>
          <span className="flex items-center gap-2 text-sm text-slate-500">{busy ? <><Loader2 className="h-4 w-4 animate-spin" />กำลังประมวลผล</> : <><CheckCircle2 className="h-4 w-4 text-emerald-600" />พร้อมใช้งาน</>}</span>
        </div>
      </header>
      <div className="mx-auto max-w-[1500px] space-y-4 px-4 py-5 md:px-7">
        <div className="grid max-w-xl grid-cols-2 gap-2 rounded-xl border border-slate-200 bg-white p-1.5 shadow-sm">
          <button onClick={() => { setSource("dataset"); setResult(null); setError(""); }} className={`inline-flex h-10 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-4 text-sm font-semibold ${source === "dataset" ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-50"}`}><Database className="h-4 w-4" />Dataset</button>
          <button onClick={() => { setSource("manual"); setResult(null); setError(""); }} className={`inline-flex h-10 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-4 text-sm font-semibold ${source === "manual" ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-50"}`}><Upload className="h-4 w-4" />Manual</button>
        </div>
        <p className="text-sm font-medium text-slate-600">{source === "dataset" ? "เลือกเอกสารจาก Dataset → เทียบกรอบเฉลย, CRAFT และ Projection + Adaptive → ดูผล OCR" : "อัปโหลดรูปหรือ PDF → เทียบกรอบ CRAFT กับ Projection + Adaptive → ดูผล OCR"}</p>
        <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="mb-3"><h2 className="font-semibold">CRAFT เทียบกับ Projection + Adaptive</h2><p className="mt-1 text-sm text-slate-500">ตรวจจับกรอบข้อความทั้งหน้า แล้วเปรียบเทียบผล OCR ด้วย Tesseract ภาษาไทยสองชุด</p></div>
          <div className="grid gap-3 lg:grid-cols-[minmax(240px,1fr)_180px_auto] lg:items-end">
            {source === "dataset" ? <label className="space-y-1.5 text-xs font-medium text-slate-500">เลือกเอกสารจาก Dataset ({datasetItems.length} ไฟล์)<select className="mt-1 block h-11 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800" value={datasetSelection} onChange={(event) => { setDatasetSelection(event.target.value); setResult(null); }}><optgroup label="Testing">{datasetItems.filter((item) => item.split === "test").map((item) => <option key={`test:${item.id}`} value={`test:${item.id}`}>test · {item.id} · {item.annotation_count} กล่องเฉลย</option>)}</optgroup><optgroup label="Training">{datasetItems.filter((item) => item.split === "train").map((item) => <option key={`train:${item.id}`} value={`train:${item.id}`}>train · {item.id} · {item.annotation_count} กล่องเฉลย</option>)}</optgroup></select></label> : <div className="space-y-1.5"><label htmlFor="document-file" className="text-xs font-medium text-slate-500">เลือกรูปเอกสารหรือ PDF</label><div className="flex h-11 min-w-0 items-center gap-3 rounded-lg border border-slate-200 px-3"><input id="document-file" className="sr-only" type="file" accept="image/*,.pdf,application/pdf" onChange={(event) => void selectFile(event.target.files?.[0] ?? null)} /><label htmlFor="document-file" className="inline-flex shrink-0 cursor-pointer items-center gap-2 rounded-md bg-slate-100 px-3 py-2 text-sm font-medium hover:bg-slate-200"><Upload className="h-4 w-4" />เลือกรูปหรือ PDF</label><span className="min-w-0 truncate text-sm text-slate-500">{file?.name ?? "ยังไม่ได้เลือกไฟล์"}</span></div></div>}
            {source === "manual" && file?.name.toLowerCase().endsWith(".pdf") && <label className="space-y-1.5 text-xs font-medium text-slate-500">หน้า PDF<select className="mt-1 block h-10 w-full rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-800" value={pageIndex} onChange={(event) => { setPageIndex(Number(event.target.value)); setResult(null); }} disabled={pageCount < 2}>{Array.from({ length: pageCount }, (_, index) => <option key={index} value={index}>หน้า {index + 1} จาก {pageCount}</option>)}</select></label>}
            <button onClick={compare} disabled={busy || (source === "manual" ? !file : !selectedDataset)} className="inline-flex h-11 min-w-max items-center justify-center gap-2 whitespace-nowrap rounded-lg bg-blue-600 px-5 text-sm font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50">{busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileImage className="h-4 w-4" />}Start OCR</button>
          </div>
          <details className="mt-3 rounded-lg border border-slate-200">
            <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-sm font-medium text-slate-700"><SlidersHorizontal className="h-4 w-4" />ตัวเลือกขั้นสูง</summary>
            <label className="block space-y-2 border-t border-slate-100 px-3 py-3 text-xs font-medium text-slate-500">ระยะขยายกรอบตามความสูงบรรทัด (Adaptive α) <span className="font-mono text-slate-800">{alpha.toFixed(2)}</span><input className="block w-full max-w-md accent-blue-600" type="range" min="0.05" max="0.6" step="0.05" value={alpha} onChange={(event) => setAlpha(Number(event.target.value))} /></label>
          </details>
          <p className="mt-3 text-xs text-slate-400">{source === "dataset" && "กรอบเส้นประสีส้ม = กรอบเฉลยจาก Dataset · "}กรอบสีน้ำเงิน = CRAFT · กรอบเส้นประสีเขียว = Projection + Adaptive · OCR ใช้ `tha` และ `tha+eng`</p>
        </section>
        <ResearchSummary />
        {error && <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700"><AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /><pre className="whitespace-pre-wrap">{error}</pre></div>}
        {!result && !busy && <div className="flex min-h-48 flex-col items-center justify-center gap-3 rounded-2xl border border-dashed border-slate-300 bg-white text-center text-slate-400"><FileText className="h-9 w-9" /><p>{source === "dataset" ? "เลือกเอกสารจาก Dataset แล้วกดเปรียบเทียบ" : "อัปโหลดรูปหรือ PDF เพื่อเริ่มเปรียบเทียบ"}</p></div>}
        {busy && <div className="flex items-center gap-3 rounded-xl border border-blue-100 bg-blue-50 p-3 text-sm text-blue-800"><Loader2 className="h-4 w-4 animate-spin" />{progress || "กำลังตรวจจับกรอบข้อความ…"}</div>}
        {result && <section className="grid items-start gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm lg:sticky lg:top-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3"><div><h2 className="font-semibold">กรอบข้อความบนเอกสาร</h2><p className="text-xs text-slate-500">{result.name} · {result.width.toLocaleString()} × {result.height.toLocaleString()} px</p></div><div className="flex flex-wrap gap-3 text-sm">{result.ground_truth.boxes.length > 0 && <label className="flex items-center gap-2"><input type="checkbox" checked={showGroundTruth} onChange={(event) => setShowGroundTruth(event.target.checked)} /><span className="h-2.5 w-2.5 rounded-sm bg-amber-500" />กรอบเฉลย ({result.ground_truth.boxes.length})</label>}<label className="flex items-center gap-2"><input type="checkbox" checked={showCraft} onChange={(event) => setShowCraft(event.target.checked)} /><span className="h-2.5 w-2.5 rounded-sm" style={{ background: COLORS.craft }} />CRAFT ({result.craft.boxes.length})</label><label className="flex items-center gap-2"><input type="checkbox" checked={showProjection} onChange={(event) => setShowProjection(event.target.checked)} /><span className="h-2.5 w-2.5 rounded-sm bg-green-600" />Projection + Adaptive ({result.projection_adaptive.boxes.length})</label></div></div>
            <DocumentPreview data={result} showCraft={showCraft} showProjection={showProjection} showGroundTruth={showGroundTruth} />
          </div>
          <div className="space-y-4">
            <MethodResults detector={result.craft} title="CRAFT" color={COLORS.craft} busy={busy} />
            <MethodResults detector={result.projection_adaptive} title={`Projection + Adaptive (α=${alpha.toFixed(2)})`} color={COLORS.projection} busy={busy} />
          </div>
        </section>}
      </div>
    </main>
  );
}
