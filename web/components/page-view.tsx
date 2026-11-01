"use client";
import { fmtMs } from "@/lib/fmt-ms";
import { useMemo, useRef, useState } from "react";
import { Upload, ScanSearch, ScanText, Loader2, FileText, Percent, Timer, AlertCircle, FileImage, Target, Eye, EyeOff } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Textarea } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

const API = process.env.NEXT_PUBLIC_API_URL ?? "";
type Box = [number, number, number, number];
interface Best { key: string; value: string; cer: number; similarity: number }
interface EngOut { engine: string; model: string; hyp: string; ms: number; error?: string; best?: Best }
interface Res { i: number; box: Box; engines: Record<string, EngOut> }
interface Field { key: string; value: string; box: number | null; hyp: string; cer: number; similarity: number }
interface Sum { boxes: number; total_ms: number; mean_ms: number; box_mean_similarity: number | null; boxes_matched_80: number;
  field_mean_similarity: number | null; field_mean_cer: number | null; fields_found_80: number; fields_total: number; fields: Field[] }
interface Page { page_id: string; image: string; w: number; h: number; name?: string }

const simColor = (s?: number) => s === undefined ? "text-muted-foreground" : s >= 80 ? "text-emerald-600" : s >= 50 ? "text-amber-600" : "text-red-600";
const btn = "inline-flex items-center justify-center gap-2 rounded-md px-4 py-2 text-sm font-medium disabled:opacity-50";

export function PageView() {
  const [page, setPage] = useState<Page | null>(null);
  const [boxes, setBoxes] = useState<Box[]>([]), [detMs, setDetMs] = useState<number | null>(null);
  const [expected, setExpected] = useState("");
  const [engine, setEngine] = useState("tesseract");
  const [res, setRes] = useState<Res[] | null>(null), [sum, setSum] = useState<Record<string, Sum> | null>(null), [wall, setWall] = useState<number | null>(null);
  const [busy, setBusy] = useState(""), [err, setErr] = useState(""), [sel, setSel] = useState<number | null>(null), [showText, setShowText] = useState(true);
  const fileRef = useRef<HTMLInputElement>(null);
  const engines = engine === "both" ? ["tesseract", "typhoon"] : [engine];

  const call = async (label: string, f: () => Promise<void>) => {
    setBusy(label); setErr("");
    try { await f(); } catch (e) { setErr(String(e)); } finally { setBusy(""); }
  };
  const j = async (r: Response) => { if (!r.ok) throw new Error(`${r.status} ${await r.text()}`); return r.json(); };
  const reset = (p: Page) => { setPage(p); setBoxes([]); setRes(null); setSum(null); setDetMs(null); setSel(null); };

  const loadSample = () => call("sample", async () => { const d = await j(await fetch(`${API}/api/page/sample`)); reset(d); setExpected(d.expected); });
  const upload = (f: File) => call("upload", async () => {
    const fd = new FormData(); fd.append("file", f); reset(await j(await fetch(`${API}/api/page/upload`, { method: "POST", body: fd })));
  });
  const detect = () => page && call("detect", async () => {
    const fd = new FormData(); fd.append("page_id", page.page_id);
    const d = await j(await fetch(`${API}/api/page/detect`, { method: "POST", body: fd })); setBoxes(d.boxes); setDetMs(d.ms); setRes(null); setSum(null);
  });
  const extract = () => page && call("extract", async () => {
    const d = await j(await fetch(`${API}/api/page/extract`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ page_id: page.page_id, boxes, engine, expected }) }));
    setRes(d.results); setSum(d.summary); setWall(d.wall_ms);
  });
  const rematch = () => res && call("match", async () => {
    const d = await j(await fetch(`${API}/api/page/match`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ results: res, expected }) }));
    setRes(d.results); setSum(d.summary);
  });

  const winner = useMemo(() => {
    if (!sum) return null;
    const ks = Object.keys(sum).filter((k) => sum[k].field_mean_similarity !== null);
    if (ks.length < 2) return null;
    const [a, b] = ks.sort((x, y) => (sum[y].field_mean_similarity ?? 0) - (sum[x].field_mean_similarity ?? 0));
    return { a, b, dSim: (sum[a].field_mean_similarity ?? 0) - (sum[b].field_mean_similarity ?? 0), dMs: sum[a].total_ms - sum[b].total_ms };
  }, [sum]);

  return (
    <div className="space-y-6">
      <Card><CardHeader><CardTitle className="flex items-center gap-2"><FileImage className="h-5 w-5" />Page mode — CRAFT → Extract → เทียบ Expected</CardTitle></CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <input ref={fileRef} type="file" accept="image/*,application/pdf" className="hidden" onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
            <button className={`${btn} border hover:bg-muted`} onClick={() => fileRef.current?.click()} disabled={!!busy}><Upload className="h-4 w-4" />อัปโหลดภาพ / PDF (หน้า 1)</button>
            <button className={`${btn} border hover:bg-muted`} onClick={loadSample} disabled={!!busy}><FileText className="h-4 w-4" />Sample: DKSH ใบขน</button>
            <button className={`${btn} bg-primary text-primary-foreground hover:opacity-90`} onClick={detect} disabled={!page || !!busy}>{busy === "detect" ? <Loader2 className="h-4 w-4 animate-spin" /> : <ScanSearch className="h-4 w-4" />}Detect CRAFT</button>
            <div className="w-56"><Select value={engine} onValueChange={setEngine}><SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent><SelectItem value="tesseract">Tesseract (tha+eng)</SelectItem><SelectItem value="typhoon">Typhoon (cloud, ใช้ token)</SelectItem><SelectItem value="both">Both</SelectItem></SelectContent></Select></div>
            <button className={`${btn} bg-primary text-primary-foreground hover:opacity-90`} onClick={extract} disabled={!boxes.length || !!busy}>{busy === "extract" ? <Loader2 className="h-4 w-4 animate-spin" /> : <ScanText className="h-4 w-4" />}Extract ({boxes.length} boxes)</button>
          </div>
          <div className="flex flex-wrap gap-4 text-sm text-muted-foreground">
            {page && <span>{page.name} · {page.w}×{page.h}px</span>}
            {detMs !== null && <span className="flex items-center gap-1"><Timer className="h-4 w-4" />CRAFT {fmtMs(detMs)} · {boxes.length} boxes</span>}
            {wall !== null && <span className="flex items-center gap-1"><Timer className="h-4 w-4" />Extract wall {fmtMs(wall)}</span>}
            {busy && <span className="flex items-center gap-1"><Loader2 className="h-4 w-4 animate-spin" />{busy}…</span>}
            {engine !== "tesseract" && boxes.length > 0 && <span className="text-amber-600">Typhoon จะยิง {boxes.length} requests</span>}
          </div>
          {err && <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700"><AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /><pre className="whitespace-pre-wrap">{err}</pre></div>}
        </CardContent></Card>

      {page && <Card><CardContent className="pt-6">
        <div className="mb-2 flex justify-end"><button className="flex items-center gap-1 text-xs text-muted-foreground" onClick={() => setShowText(!showText)}>{showText ? <EyeOff className="h-3 w-3" /> : <Eye className="h-3 w-3" />}ข้อความบนกรอบ</button></div>
        <div className="relative w-full overflow-auto rounded border">
          <svg viewBox={`0 0 ${page.w} ${page.h}`} className="block w-full">
            <image href={page.image} width={page.w} height={page.h} />
            {boxes.map((b, i) => {
              const s = res?.[i]?.engines[engines[0]]?.best?.similarity;
              const c = s === undefined ? "#2563eb" : s >= 80 ? "#059669" : s >= 50 ? "#d97706" : "#dc2626";
              return <g key={i} onClick={() => setSel(i)} className="cursor-pointer">
                <rect x={b[0]} y={b[1]} width={b[2]} height={b[3]} fill={sel === i ? c + "33" : c + "14"} stroke={c} strokeWidth={sel === i ? 3 : 1.5} />
                {showText && <text x={b[0]} y={b[1] - 2} fontSize={11} fill={c}>{i}{s !== undefined ? ` ${s.toFixed(0)}%` : ""}</text>}
              </g>;
            })}
          </svg>
        </div>
        {sel !== null && res?.[sel] && <div className="mt-2 rounded border bg-muted/40 p-2 text-sm">#{sel}: {engines.map((e) => <div key={e}><b>{e}</b>: {res[sel].engines[e]?.hyp || "∅"} <span className={simColor(res[sel].engines[e]?.best?.similarity)}>{res[sel].engines[e]?.best ? `→ ${res[sel].engines[e]!.best!.key} (${res[sel].engines[e]!.best!.similarity}%)` : ""}</span></div>)}</div>}
      </CardContent></Card>}

      <Card><CardHeader><CardTitle className="flex items-center gap-2"><Target className="h-5 w-5" />Expected (JSON หรือ 1 บรรทัด = 1 ค่า)</CardTitle></CardHeader>
        <CardContent className="space-y-2"><Textarea rows={6} value={expected} onChange={(e) => setExpected(e.target.value)} className="font-mono text-xs" />
          <button className={`${btn} border hover:bg-muted`} onClick={rematch} disabled={!res || !!busy}><Percent className="h-4 w-4" />เทียบใหม่ (ไม่ OCR ซ้ำ)</button></CardContent></Card>

      {sum && <Card><CardHeader><CardTitle className="flex items-center gap-2"><Percent className="h-5 w-5" />สรุป — similarity = (1−CER)×100</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          {winner && <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm">ผู้ชนะ: <b>{winner.a}</b> แม่นกว่า {winner.b} +{winner.dSim.toFixed(1)}% (field similarity) · เวลารวมต่าง {winner.dMs >= 0 ? "+" : "−"}{fmtMs(Math.abs(winner.dMs))}</div>}
          <Table><TableHeader><TableRow><TableHead>Engine</TableHead><TableHead>Field similarity</TableHead><TableHead>Field CER</TableHead><TableHead>Fields ≥80%</TableHead><TableHead>Box similarity</TableHead><TableHead>Boxes ≥80%</TableHead><TableHead>เวลา/กรอบ</TableHead><TableHead>เวลารวม</TableHead></TableRow></TableHeader>
            <TableBody>{Object.entries(sum).map(([k, s]) => <TableRow key={k}><TableCell className="font-medium">{k}</TableCell>
              <TableCell className={simColor(s.field_mean_similarity ?? undefined)}>{s.field_mean_similarity ?? "-"}%</TableCell><TableCell>{s.field_mean_cer ?? "-"}</TableCell>
              <TableCell>{s.fields_found_80}/{s.fields_total}</TableCell><TableCell>{s.box_mean_similarity ?? "-"}%</TableCell><TableCell>{s.boxes_matched_80}/{s.boxes}</TableCell>
              <TableCell>{fmtMs(s.mean_ms)}</TableCell><TableCell>{fmtMs(s.total_ms)}</TableCell></TableRow>)}</TableBody></Table>
          <p className="text-xs text-muted-foreground">Field = ค่าแต่ละช่องใน Expected หา box ที่ใกล้สุด · Box = ข้อความแต่ละกรอบหา Expected ที่ใกล้สุด (กรอบที่ไม่อยู่ใน Expected จะดึงค่าเฉลี่ยลง)</p>
        </CardContent></Card>}

      {sum && <Card><CardHeader><CardTitle>ราย field (Expected → OCR)</CardTitle></CardHeader><CardContent>
        <Table><TableHeader><TableRow><TableHead>Field</TableHead><TableHead>Expected</TableHead>{engines.map((e) => <TableHead key={e}>{e}</TableHead>)}</TableRow></TableHeader>
          <TableBody>{sum[engines[0]]?.fields.map((f, i) => <TableRow key={i}><TableCell className="font-mono text-xs">{f.key}</TableCell><TableCell>{f.value}</TableCell>
            {engines.map((e) => { const g = sum[e]?.fields[i]; return <TableCell key={e} onClick={() => g?.box != null && setSel(g.box)} className="cursor-pointer">
              <div>{g?.hyp || "∅"}</div><div className={`text-xs ${simColor(g?.similarity)}`}>{g?.similarity}% · CER {g?.cer}</div></TableCell>; })}</TableRow>)}</TableBody></Table>
      </CardContent></Card>}

      {res && <Card><CardHeader><CardTitle>ราย box (OCR text + ms)</CardTitle></CardHeader><CardContent>
        <Table><TableHeader><TableRow><TableHead>#</TableHead>{engines.map((e) => <TableHead key={e}>{e}</TableHead>)}</TableRow></TableHeader>
          <TableBody>{res.map((r) => <TableRow key={r.i} onClick={() => setSel(r.i)} className={`cursor-pointer ${sel === r.i ? "bg-muted" : ""}`}><TableCell>{r.i}</TableCell>
            {engines.map((e) => { const o = r.engines[e]; return <TableCell key={e}><div>{o?.hyp || <span className="text-muted-foreground">{o?.error ?? "∅"}</span>}</div>
              <div className="text-xs text-muted-foreground">{fmtMs(o?.ms)}{o?.best && <span className={simColor(o.best.similarity)}> · {o.best.key} {o.best.similarity}%</span>}</div></TableCell>; })}</TableRow>)}</TableBody></Table>
      </CardContent></Card>}
    </div>
  );
}
