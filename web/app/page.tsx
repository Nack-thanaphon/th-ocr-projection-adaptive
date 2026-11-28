"use client";

import { useEffect, useMemo, useState } from "react";
import { AlertCircle, CheckCircle2, Database, FileImage, FileText, Loader2, Minus, Plus, RotateCcw, Save, ScanText, SlidersHorizontal, Trash2, Upload } from "lucide-react";

import { ResearchSummary } from "@/components/research-summary";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

/* Per-box match score (0-100) between an OCR line and the ground-truth line in the same region. */
function levenshtein(a: string, b: string): number {
  const m = a.length, n = b.length;
  if (!m) return n;
  if (!n) return m;
  let prev = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i += 1) {
    const curr = [i];
    for (let j = 1; j <= n; j += 1) curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    prev = curr;
  }
  return prev[n];
}

function similarity(hyp: string, ref: string): number | null {
  const hypothesis = hyp.trim();
  const reference = ref.trim();
  if (!reference || !hypothesis) return null;
  const distance = levenshtein(hypothesis, reference);
  return Math.round(Math.max(0, 1 - distance / Math.max(reference.length, hypothesis.length)) * 100);
}

type OcrRow = { text: string; ms: number; error?: string };
type OcrRun = { rows: OcrRow[]; total_ms: number; mean_ms: number; error: string | null };
type Language = "tha" | "tha+eng";
type Detector = { label: string; boxes: number[][]; ms: number; error: string | null; ocr: Partial<Record<Language, OcrRun>> };
type GroundTruth = { label: string; boxes: number[][]; texts: string[]; labels: string[] };
type Source = { kind: "dataset" | "manual"; split: string | null; id: string | null };
type CompareResult = { image: string; width: number; height: number; name: string; ground_truth: GroundTruth; source: Source; craft: Detector; projection_adaptive: Detector };
type GroundTruthItem = { box: number[]; text: string; label: string };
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
  const texts = Array.isArray(value.ground_truth.texts)
    ? value.ground_truth.texts.map((text) => (typeof text === "string" ? text : "")) : [];
  const labels = Array.isArray(value.ground_truth.labels)
    ? value.ground_truth.labels.map((label) => (typeof label === "string" ? label : "")) : [];
  const sourceValue = isRecord(value.source) ? value.source : {};
  return { image: value.image, width: value.width, height: value.height, name: value.name,
    ground_truth: { label: value.ground_truth.label, boxes: groundTruthBoxes, texts, labels },
    source: { kind: sourceValue.kind === "dataset" ? "dataset" : "manual",
      split: typeof sourceValue.split === "string" ? sourceValue.split : null,
      id: typeof sourceValue.id === "string" ? sourceValue.id : null },
    craft: parseDetector(value.craft), projection_adaptive: parseDetector(value.projection_adaptive) };
}

const COLORS = { craft: "#2563eb", projection: "#16a34a" };

function matchTruth(box: number[], truth: GroundTruthItem[]): GroundTruthItem | null {
  const [x, y, w, h] = box;
  const cx = x + w / 2, cy = y + h / 2;
  return truth.find((item) => cx >= item.box[0] && cx <= item.box[0] + item.box[2] && cy >= item.box[1] && cy <= item.box[1] + item.box[3]) ?? null;
}

/* Accuracy per detected box = similarity of its OCR text (tha+eng) to the ground-truth text covering the same region. */
function scoreDetector(boxes: number[][], detector: Detector, truth: GroundTruthItem[]): Map<number, number> {
  const scores = new Map<number, number>();
  const rows = detector.ocr["tha+eng"]?.rows ?? detector.ocr.tha?.rows ?? [];
  boxes.forEach((box, index) => {
    const match = matchTruth(box, truth);
    if (!match || !match.text.trim()) return;
    const text = rows[index]?.text ?? "";
    const score = similarity(text, match.text);
    if (score === null) return;
    scores.set(index, score);
  });
  return scores;
}

function averageScore(scores: Map<number, number>): number | null {
  if (scores.size === 0) return null;
  const values = [...scores.values()];
  return Math.round(values.reduce((sum, value) => sum + value, 0) / values.length);
}

function accuracyBadge(score: number): string {
  if (score >= 90) return "#15803d";
  if (score >= 70) return "#b45309";
  return "#b91c1c";
}

function DocumentPreview({ data, showCraft, showProjection, showGroundTruth, groundTruth, onSelectGroundTruth }: {
  data: CompareResult; showCraft: boolean; showProjection: boolean; showGroundTruth: boolean;
  groundTruth: GroundTruthItem[]; onSelectGroundTruth: (index: number) => void;
}) {
  const [zoom, setZoom] = useState(1);
  const stroke = Math.max(4, data.width / 350) / zoom;
  const clamp = (value: number) => Math.min(5, Math.max(1, Number(value.toFixed(2))));
  const craftScores = scoreDetector(data.craft.boxes, data.craft, groundTruth);
  const projectionScores = scoreDetector(data.projection_adaptive.boxes, data.projection_adaptive, groundTruth);
  const craftAverage = averageScore(craftScores);
  const projectionAverage = averageScore(projectionScores);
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
          <div className="pointer-events-none absolute inset-0">
            {showCraft && craftAverage !== null && (
              <span className="absolute left-2 top-2 rounded-md bg-blue-600/90 px-2 py-0.5 text-[10px] font-semibold text-white">CRAFT เฉลี่ย {craftAverage}%</span>
            )}
            {showProjection && projectionAverage !== null && (
              <span className="absolute left-2 top-8 rounded-md bg-green-600/90 px-2 py-0.5 text-[10px] font-semibold text-white">Projection เฉลี่ย {projectionAverage}%</span>
            )}
            {showCraft && data.craft.boxes.map(([x, y, w, h], i) => {
              const score = craftScores.get(i);
              if (score === undefined) return null;
              return <span key={`cs-${i}`} className="absolute -translate-x-1/2 rounded px-1 text-[9px] font-bold text-white" style={{ left: `${((x + w / 2) / data.width) * 100}%`, top: `${(y / data.height) * 100}%`, background: accuracyBadge(score) }}>{score}</span>;
            })}
            {showProjection && data.projection_adaptive.boxes.map(([x, y, w, h], i) => {
              const score = projectionScores.get(i);
              if (score === undefined) return null;
              return <span key={`ps-${i}`} className="absolute -translate-x-1/2 rounded px-1 text-[9px] font-bold text-white" style={{ left: `${((x + w / 2) / data.width) * 100}%`, top: `${((y + h) / data.height) * 100}%`, background: accuracyBadge(score) }}>{score}</span>;
            })}
          </div>
          <svg viewBox={`0 0 ${data.width} ${data.height}`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full">
            {showGroundTruth && groundTruth.map((item, i) => {
              const [x, y, w, h] = item.box;
              return <g key={`gt-${i}`} className="cursor-pointer" onClick={() => onSelectGroundTruth(i)}>
                <rect x={x} y={y} width={w} height={h} fill="transparent" />
                <title>{item.text || "(ว่าง) — คลิกเพื่อใส่ข้อความเฉลย"}</title>
              </g>;
            })}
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
  const [groundTruth, setGroundTruth] = useState<GroundTruthItem[]>([]);
  const [editIndex, setEditIndex] = useState<number | null>(null);
  const [editText, setEditText] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveNote, setSaveNote] = useState("");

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

  function openEditor(index: number) {
    setEditIndex(index);
    setEditText(groundTruth[index]?.text ?? "");
  }

  function commitEdit() {
    if (editIndex === null) return;
    setGroundTruth((items) => items.map((item, i) => (i === editIndex ? { ...item, text: editText } : item)));
    setEditIndex(null);
    setSaveNote("แก้ไขแล้ว — ยังไม่บันทึก");
  }

  function removeGroundTruth(index: number) {
    setGroundTruth((items) => items.filter((_, i) => i !== index));
    setEditIndex(null);
    setSaveNote("แก้ไขแล้ว — ยังไม่บันทึก");
  }

  async function saveAnnotations() {
    if (!result || result.source.kind !== "dataset" || !result.source.split || !result.source.id) return;
    setSaving(true); setSaveNote("");
    try {
      const response = await fetch("/api/page/dataset/annotate", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ split: result.source.split, id: result.source.id, boxes: groundTruth }),
      });
      if (!response.ok) throw new Error(await response.text());
      setSaveNote(`บันทึกกล่องเฉลย ${groundTruth.length} กล่องลง Dataset แล้ว`);
    } catch (cause) { setSaveNote(cause instanceof Error ? `บันทึกไม่สำเร็จ: ${cause.message}` : "บันทึกไม่สำเร็จ"); }
    finally { setSaving(false); }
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
      setEditIndex(null);
      setSaveNote("");
      setGroundTruth(detected.ground_truth.boxes.length > 0
        ? detected.ground_truth.boxes.map((box, i) => ({ box, text: detected.ground_truth.texts[i] ?? "", label: detected.ground_truth.labels[i] ?? "question" }))
        : detected.projection_adaptive.boxes.map((box) => ({ box, text: "", label: "question" })));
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
          <button onClick={() => { setSource("dataset"); setResult(null); setGroundTruth([]); setError(""); }} className={`inline-flex h-10 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-4 text-sm font-semibold ${source === "dataset" ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-50"}`}><Database className="h-4 w-4" />Dataset</button>
          <button onClick={() => { setSource("manual"); setResult(null); setGroundTruth([]); setError(""); }} className={`inline-flex h-10 items-center justify-center gap-2 whitespace-nowrap rounded-lg px-4 text-sm font-semibold ${source === "manual" ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-50"}`}><Upload className="h-4 w-4" />Manual</button>
        </div>
        <p className="text-sm font-medium text-slate-600">{source === "dataset" ? "เลือกเอกสารจาก Dataset → เทียบกรอบเฉลย, CRAFT และ Projection + Adaptive → ดูผล OCR" : "อัปโหลดรูปหรือ PDF → เทียบกรอบ CRAFT กับ Projection + Adaptive → ดูผล OCR"}</p>
        <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="mb-3"><h2 className="font-semibold">CRAFT เทียบกับ Projection + Adaptive</h2><p className="mt-1 text-sm text-slate-500">ตรวจจับกรอบข้อความทั้งหน้า แล้วเปรียบเทียบผล OCR ด้วย Tesseract ภาษาไทยสองชุด</p></div>
          <div className="grid gap-3 lg:grid-cols-[minmax(240px,1fr)_180px_auto] lg:items-end">
            {source === "dataset" ? <div className="space-y-1.5 text-xs font-medium text-slate-500"><span>เลือกเอกสารจาก Dataset ({datasetItems.length} ไฟล์)</span><Select value={datasetSelection} onValueChange={(value) => { setDatasetSelection(value); setResult(null); setGroundTruth([]); }}><SelectTrigger className="mt-1 h-11 w-full rounded-lg border-slate-200 text-sm"><SelectValue placeholder="เลือกเอกสาร" /></SelectTrigger><SelectContent><div className="px-2 py-1.5 text-xs font-semibold text-slate-400">Testing</div>{datasetItems.filter((item) => item.split === "test").map((item) => <SelectItem key={`test:${item.id}`} value={`test:${item.id}`}>test · {item.id} · {item.annotation_count} กล่องเฉลย</SelectItem>)}<div className="px-2 py-1.5 text-xs font-semibold text-slate-400">Training</div>{datasetItems.filter((item) => item.split === "train").map((item) => <SelectItem key={`train:${item.id}`} value={`train:${item.id}`}>train · {item.id} · {item.annotation_count} กล่องเฉลย</SelectItem>)}</SelectContent></Select></div> : <div className="space-y-1.5"><label htmlFor="document-file" className="text-xs font-medium text-slate-500">เลือกรูปเอกสารหรือ PDF</label><div className="flex h-11 min-w-0 items-center gap-3 rounded-lg border border-slate-200 px-3"><input id="document-file" className="sr-only" type="file" accept="image/*,.pdf,application/pdf" onChange={(event) => void selectFile(event.target.files?.[0] ?? null)} /><label htmlFor="document-file" className="inline-flex shrink-0 cursor-pointer items-center gap-2 rounded-md bg-slate-100 px-3 py-2 text-sm font-medium hover:bg-slate-200"><Upload className="h-4 w-4" />เลือกรูปหรือ PDF</label><span className="min-w-0 truncate text-sm text-slate-500">{file?.name ?? "ยังไม่ได้เลือกไฟล์"}</span></div></div>}
            {source === "manual" && file?.name.toLowerCase().endsWith(".pdf") && <div className="space-y-1.5 text-xs font-medium text-slate-500"><span>หน้า PDF</span><Select value={String(pageIndex)} onValueChange={(value) => { setPageIndex(Number(value)); setResult(null); setGroundTruth([]); }} disabled={pageCount < 2}><SelectTrigger className="mt-1 h-10 w-full rounded-lg border-slate-200 text-sm"><SelectValue /></SelectTrigger><SelectContent>{Array.from({ length: pageCount }, (_, index) => <SelectItem key={index} value={String(index)}>หน้า {index + 1} จาก {pageCount}</SelectItem>)}</SelectContent></Select></div>}
            <button onClick={compare} disabled={busy || (source === "manual" ? !file : !selectedDataset)} className="inline-flex h-11 min-w-max items-center justify-center gap-2 whitespace-nowrap rounded-lg bg-blue-600 px-5 text-sm font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50">{busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileImage className="h-4 w-4" />}Start OCR</button>
          </div>
          <details className="mt-3 rounded-lg border border-slate-200">
            <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-sm font-medium text-slate-700"><SlidersHorizontal className="h-4 w-4" />ตัวเลือกขั้นสูง</summary>
            <label className="block space-y-2 border-t border-slate-100 px-3 py-3 text-xs font-medium text-slate-500">ระยะขยายกรอบตามความสูงบรรทัด (Adaptive α) <span className="font-mono text-slate-800">{alpha.toFixed(2)}</span><input className="block w-full max-w-md accent-blue-600" type="range" min="0.05" max="0.6" step="0.05" value={alpha} onChange={(event) => setAlpha(Number(event.target.value))} /></label>
          </details>
          <p className="mt-3 text-xs text-slate-400">กรอบเส้นประสีส้ม = กล่องเฉลย (แก้ไขได้) · กรอบสีน้ำเงิน = CRAFT · กรอบเส้นประสีเขียว = Projection + Adaptive · ตัวเลขบนกล่อง = ความแม่นเทียบกับเฉลย (tha+eng) · OCR ใช้ `tha` และ `tha+eng`</p>
        </section>
        <ResearchSummary />
        {error && <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700"><AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /><pre className="whitespace-pre-wrap">{error}</pre></div>}
        {!result && !busy && <div className="flex min-h-48 flex-col items-center justify-center gap-3 rounded-2xl border border-dashed border-slate-300 bg-white text-center text-slate-400"><FileText className="h-9 w-9" /><p>{source === "dataset" ? "เลือกเอกสารจาก Dataset แล้วกด Start OCR" : "อัปโหลดรูปหรือ PDF เพื่อเริ่ม"}</p></div>}
        {busy && <div className="flex items-center gap-3 rounded-xl border border-blue-100 bg-blue-50 p-3 text-sm text-blue-800"><Loader2 className="h-4 w-4 animate-spin" />{progress || "กำลังตรวจจับกรอบข้อความ…"}</div>}
        {result && <section className="grid items-start gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm lg:sticky lg:top-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3"><div><h2 className="font-semibold">กรอบข้อความบนเอกสาร</h2><p className="text-xs text-slate-500">{result.name} · {result.width.toLocaleString()} × {result.height.toLocaleString()} px</p></div><div className="flex flex-wrap gap-3 text-sm">{groundTruth.length > 0 && <label className="flex items-center gap-2"><input type="checkbox" checked={showGroundTruth} onChange={(event) => setShowGroundTruth(event.target.checked)} /><span className="h-2.5 w-2.5 rounded-sm bg-amber-500" />กล่องเฉลย ({groundTruth.length})</label>}<label className="flex items-center gap-2"><input type="checkbox" checked={showCraft} onChange={(event) => setShowCraft(event.target.checked)} /><span className="h-2.5 w-2.5 rounded-sm" style={{ background: COLORS.craft }} />CRAFT ({result.craft.boxes.length})</label><label className="flex items-center gap-2"><input type="checkbox" checked={showProjection} onChange={(event) => setShowProjection(event.target.checked)} /><span className="h-2.5 w-2.5 rounded-sm bg-green-600" />Projection + Adaptive ({result.projection_adaptive.boxes.length})</label></div></div>
            <DocumentPreview data={result} showCraft={showCraft} showProjection={showProjection} showGroundTruth={showGroundTruth} groundTruth={groundTruth} onSelectGroundTruth={openEditor} />
            <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50/50 p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-amber-900">กล่องเฉลย ({groundTruth.length}){result.source.kind === "manual" && <span className="ml-2 text-xs font-normal text-amber-700">จากกรอบที่ตรวจจับได้ — คลิกกล่องเพื่อใส่ข้อความ</span>}</h3>
                {result.source.kind === "dataset" && <button type="button" onClick={saveAnnotations} disabled={saving} className="inline-flex items-center gap-1.5 rounded-md bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-700 disabled:opacity-50">{saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}บันทึกกล่องเฉลย</button>}
              </div>
              {saveNote && <p className="mb-2 text-xs text-amber-800">{saveNote}</p>}
              {editIndex !== null && <div className="mb-2 flex items-center gap-2 rounded-lg border border-amber-300 bg-white p-2"><span className="text-xs font-medium text-slate-500">กล่องที่ {editIndex + 1}</span><input autoFocus value={editText} onChange={(event) => setEditText(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") commitEdit(); if (event.key === "Escape") setEditIndex(null); }} placeholder="พิมพ์ข้อความเฉลยของกล่องนี้" className="min-w-0 flex-1 rounded-md border border-slate-200 px-2 py-1 text-sm" /><button type="button" onClick={commitEdit} className="rounded-md bg-slate-900 px-3 py-1 text-xs font-semibold text-white">ตกลง</button><button type="button" onClick={() => removeGroundTruth(editIndex)} className="rounded-md border border-red-200 p-1.5 text-red-600 hover:bg-red-50" aria-label="ลบกล่องนี้"><Trash2 className="h-3.5 w-3.5" /></button></div>}
              <div className="max-h-56 space-y-1 overflow-y-auto">
                {groundTruth.length === 0 && <p className="text-sm text-slate-400">ไม่มีกล่องเฉลย — เลือกเอกสารจาก Dataset หรือรัน OCR เพื่อดึงกล่องจากเอกสาร</p>}
                {groundTruth.map((item, i) => <button type="button" key={i} onClick={() => openEditor(i)} className={`flex w-full items-center gap-2 rounded-md border px-2 py-1.5 text-left text-sm ${editIndex === i ? "border-amber-400 bg-white" : "border-transparent bg-white/60 hover:bg-white"}`}>
                  <span className="font-mono text-xs text-slate-400">{i + 1}</span>
                  <span className="min-w-0 flex-1 truncate">{item.text || <span className="italic text-slate-400">ยังไม่มีข้อความเฉลย</span>}</span>
                  <span className="shrink-0 text-[10px] text-slate-400">{item.box[2]}×{item.box[3]}</span>
                </button>)}
              </div>
            </div>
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
