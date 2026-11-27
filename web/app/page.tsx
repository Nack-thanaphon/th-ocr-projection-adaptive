"use client";
import { fmtMs } from "@/lib/fmt-ms";
import { cer as calcCer } from "@/lib/cer";
import { asymmetricBox, originalBox, symmetricBox, type Box } from "@/lib/boxes";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ScanText, Columns2, Square, Database, Upload, SlidersHorizontal, Loader2, CheckCircle2, Trophy, AlertCircle, ImageIcon, FileText, Layers, Download, Table2, ListChecks, Filter } from "lucide-react";
import { toPng } from "html-to-image";
import { Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Label } from "@/components/ui/label";
import { Separator } from "@/components/ui/separator";
import { Input, Textarea } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { BatchView } from "@/components/batch-view";
import { DocsView } from "@/components/docs-view";
import { PageView } from "@/components/page-view";
import { FileImage } from "lucide-react";
import { WinnerSummary } from "@/components/winner-summary";
import { BookOpen, Cpu, Cloud, Timer, Play } from "lucide-react";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

const API = process.env.NEXT_PUBLIC_API_URL ?? ""; // "" => proxied via next rewrites
const METHODS = ["original", "symmetric", "asymmetric", "adaptive"] as const;
type Method = (typeof METHODS)[number];
const COLORS: Record<Method, string> = { original: "#005aff", symmetric: "#00a0ff", asymmetric: "#c800c8", adaptive: "#00aa00" };
interface Sample { index: number; id: string; category: string; text: string }
type Engine = "tesseract";
interface EngRes { engine: Engine; model: string | null; hyp: string; ms: number; cer: number | null; error?: string }
interface Result { method: Method; params: Record<string, number>; box: Box; crop: string; hyp: string; cer: number | null; ms: number; engines: EngRes[] }
const EngIcon = ({ e }: { e: Engine }) => <Cpu className="h-3.5 w-3.5" />;
const engName = (e: EngRes) => "Tesseract";
interface RunResp { base_box: Box; width: number; height: number; image: string | null; results: Result[] }
interface PreviewBox { method: Method; params: Record<string, number>; box: Box; crop?: string }

const DASH: Record<Method | "base", string | undefined> = {
  base: "5 3",
  original: undefined,
  symmetric: "4 2",
  asymmetric: "6 2 1 2",
  adaptive: undefined,
};

function Overlay({ src, w, h, base, boxes }: { src: string; w: number; h: number; base: Box; boxes: { method: Method; box: Box }[] }) {
  const sw = Math.max(0.8, w / 900);
  return (
    <div className="relative w-full overflow-hidden rounded-lg border bg-[repeating-conic-gradient(#f4f4f5_0_25%,#fff_0_50%)] bg-[length:16px_16px]">
      <img src={src} alt="input" className="block w-full" />
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full pointer-events-none">
        <rect x={base[0]} y={base[1]} width={base[2]} height={base[3]} fill="none" stroke="#ff3b3b" strokeDasharray={DASH.base} strokeWidth={sw} />
        {boxes.map((r) => (
          <rect key={r.method} x={r.box[0]} y={r.box[1]} width={r.box[2]} height={r.box[3]} fill="none"
            stroke={COLORS[r.method]} strokeDasharray={DASH[r.method]} strokeWidth={sw} />
        ))}
      </svg>
    </div>
  );
}

function ResultCard({ r, best }: { r: Result; best: boolean }) {
  return (
    <Card className={best ? "ring-2 ring-emerald-500" : ""}>
      <CardHeader className="flex-row items-center justify-between">
        <CardTitle className="flex items-center gap-2 capitalize">
          <span className="h-3 w-3 rounded-full" style={{ background: COLORS[r.method] }} />{r.method}
        </CardTitle>
        <div className="flex items-center gap-1.5">
          {best && <Badge className="border-emerald-200 bg-emerald-50 text-emerald-700"><Trophy className="h-3 w-3" />Best</Badge>}
          
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="font-mono text-xs text-muted-foreground">{Object.entries(r.params).map(([k, v]) => `${k}=${v}`).join("  ")} · box {r.box.join(",")}</p>
        <div className="rounded-md border bg-muted/50 p-2"><img src={r.crop} alt="crop" className="max-h-28 w-auto" /></div>
        {r.engines.map((e) => (
          <div key={e.engine} className="space-y-1">
            <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground"><EngIcon e={e.engine} /><span className="font-medium text-foreground">{engName(e)}</span>
              <Badge className="font-mono"><Timer className="h-3 w-3" />{fmtMs(e.ms)}</Badge>{e.cer !== null && <Badge className="font-mono">CER {e.cer.toFixed(3)}</Badge>}</div>
            <div className="rounded-md bg-muted px-3 py-2 text-base leading-relaxed">{e.error ? <span className="text-sm text-red-600">{e.error}</span> : e.hyp || <span className="text-muted-foreground italic">(empty)</span>}</div>
          </div>))}
      </CardContent>
    </Card>
  );
}

export default function Page() {
  const [mode, setMode] = useState<"Single" | "Compare" | "Batch" | "Docs" | "Page">("Compare");
  const [category, setCategory] = useState("all");
  const [source, setSource] = useState<"Dataset" | "Upload">("Dataset");
  const [samples, setSamples] = useState<Sample[]>([]);
  const [idx, setIdx] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [img, setImg] = useState<string>("");
  const [method, setMethod] = useState<Method>("adaptive");
  const [boxSource, setBoxSource] = useState<"tight" | "craft">("tight");
  const [r, setR] = useState(0.1), [rt, setRt] = useState(0.2), [rb, setRb] = useState(0.1), [alpha, setAlpha] = useState(0.5);
  const [gt, setGt] = useState("");
  const [resp, setResp] = useState<RunResp | null>(null);
  const [preview, setPreview] = useState<PreviewBox[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const seq = useRef(0);
  const prevSeq = useRef(0);
  const capRef = useRef<HTMLDivElement>(null);
  const [saving, setSaving] = useState(false);
  const saveImage = async () => {
    if (!capRef.current) return; setSaving(true);
    try {
      const url = await toPng(capRef.current, { pixelRatio: 2, backgroundColor: "#ffffff", filter: (n) => !(n instanceof HTMLElement && n.dataset.nocapture === "1") });
      const a = document.createElement("a");
      const tag = source === "Dataset" ? (samples[idx]?.id ?? `line${idx}`) : (file?.name.replace(/\.[^.]+$/, "") ?? "upload");
      a.download = `tbr-compare_${tag}_a${alpha.toFixed(2)}.png`; a.href = url; a.click();
    } catch (e) { setErr(String(e)); } finally { setSaving(false); }
  };

  useEffect(() => {
    fetch(`${API}/api/samples`).then((x) => x.json()).then(setSamples).catch((e) => setErr(String(e)));
    fetch(`${API}/api/health`).then((x) => x.json()).then((h) => setAlpha(h.default_alpha)).catch(() => {});
  }, []);

  useEffect(() => {
    if (source !== "Dataset" || !samples.length) return;
    fetch(`${API}/api/samples/${idx}`).then((x) => x.json()).then((s) => { setImg(s.image); setGt(s.gt); });
  }, [idx, source, samples.length]);

  useEffect(() => {
    if (source !== "Upload" || !file) return;
    const u = URL.createObjectURL(file); setImg(u); setGt("");
    return () => URL.revokeObjectURL(u);
  }, [file, source]);

  const geoKey = useMemo(
    () => ({ idx, method, mode, r, rt, rb, alpha, source, boxSource, file }),
    [idx, method, mode, r, rt, rb, alpha, source, boxSource, file],
  );

  const appendGeo = useCallback((fd: FormData) => {
    fd.append("sample_index", String(geoKey.idx));
    fd.append("method", geoKey.method);
    fd.append("compare", String(geoKey.mode === "Compare"));
    fd.append("r", String(geoKey.r)); fd.append("rt", String(geoKey.rt));
    fd.append("rb", String(geoKey.rb)); fd.append("alpha", String(geoKey.alpha));
    if (geoKey.source === "Dataset") fd.append("box_source", geoKey.boxSource);
    if (geoKey.source === "Upload" && geoKey.file) fd.append("file", geoKey.file);
  }, [geoKey]);

  // Instant DOM: fixed pads locally; adaptive from last /api/preview
  const liveBoxes = useMemo(() => {
    if (!resp) return preview ?? [];
    const base = resp.base_box, H = resp.height;
    const methods = mode === "Compare" ? [...METHODS] : [method];
    const byPrev = Object.fromEntries((preview ?? []).map((p) => [p.method, p]));
    return methods.map((m) => {
      const params: Record<string, number> = m === "symmetric" ? { r } : m === "asymmetric" ? { rt, rb } : m === "adaptive" ? { alpha } : {};
      let box: Box;
      if (m === "original") box = originalBox(base, H);
      else if (m === "symmetric") box = symmetricBox(base, H, r);
      else if (m === "asymmetric") box = asymmetricBox(base, H, rt, rb);
      else box = byPrev.adaptive?.box ?? resp.results.find((x) => x.method === "adaptive")?.box ?? base;
      return { method: m, params, box, crop: byPrev[m]?.crop };
    });
  }, [resp, preview, mode, method, r, rt, rb, alpha]);

  // Live CER from Expected text — no re-OCR
  const displayResults = useMemo(() => {
    if (!resp?.results.length) return null;
    const ref = gt.trim();
    return resp.results.map((x) => {
      const live = liveBoxes.find((b) => b.method === x.method);
      const engines = x.engines.map((e) => ({
        ...e,
        cer: ref && !e.error ? Math.round(calcCer(e.hyp, gt) * 10000) / 10000 : null,
      }));
      return {
        ...x,
        params: live?.params ?? x.params,
        box: live?.box ?? x.box,
        crop: live?.crop ?? x.crop,
        hyp: engines[0]?.hyp ?? x.hyp,
        cer: engines[0]?.cer ?? null,
        engines,
      };
    });
  }, [resp, gt, liveBoxes]);

  // Fast preview (boxes+crops) while dragging — ~80ms debounce
  useEffect(() => {
    if (mode === "Batch" || mode === "Docs" || mode === "Page") return;
    if (source === "Upload" && !file) return;
    if (source === "Dataset" && !samples.length) return;
    const my = ++prevSeq.current;
    const t = setTimeout(async () => {
      try {
        const fd = new FormData(); appendGeo(fd);
        const x = await fetch(`${API}/api/preview`, { method: "POST", body: fd });
        if (!x.ok) throw new Error(await x.text());
        const j = await x.json();
        if (my !== prevSeq.current) return;
        setPreview(j.results);
        setResp((prev) => prev ? { ...prev, base_box: j.base_box, width: j.width, height: j.height, image: j.image ?? prev.image }
          : { base_box: j.base_box, width: j.width, height: j.height, image: j.image, results: [] });
      } catch (e) { if (my === prevSeq.current) setErr(String(e)); }
    }, 80);
    return () => clearTimeout(t);
  }, [mode, source, file, samples.length, appendGeo]);

  const run = useCallback(async () => {
    if (mode === "Batch" || mode === "Docs" || mode === "Page") return;
    if (source === "Upload" && !file) return;
    const my = ++seq.current;
    setBusy(true); setErr("");
    try {
      const fd = new FormData(); appendGeo(fd); fd.append("gt", gt); fd.append("engine", "tesseract");
      const x = await fetch(`${API}/api/run`, { method: "POST", body: fd });
      if (!x.ok) throw new Error(await x.text());
      const j: RunResp = await x.json();
      if (my === seq.current) { setResp(j); setPreview(j.results.map(({ method, params, box, crop }) => ({ method, params, box, crop }))); }
    } catch (e) { if (my === seq.current) setErr(String(e)); }
    finally { if (my === seq.current) setBusy(false); }
  }, [mode, source, file, appendGeo, gt]);

  // Auto OCR after params settle — ~350ms (gt edits → local CER only)
  useEffect(() => {
    if (mode === "Batch" || mode === "Docs" || mode === "Page") return;
    if (source === "Upload" && !file) return;
    if (source === "Dataset" && !samples.length) return;
    const t = setTimeout(() => {
      void (async () => {
        const my = ++seq.current;
        setBusy(true); setErr("");
        try {
          const fd = new FormData(); appendGeo(fd); fd.append("gt", gt); fd.append("engine", "tesseract");
          const x = await fetch(`${API}/api/run`, { method: "POST", body: fd });
          if (!x.ok) throw new Error(await x.text());
          const j: RunResp = await x.json();
          if (my === seq.current) { setResp(j); setPreview(j.results.map(({ method, params, box, crop }) => ({ method, params, box, crop }))); }
        } catch (e) { if (my === seq.current) setErr(String(e)); }
        finally { if (my === seq.current) setBusy(false); }
      })();
    }, 350);
    return () => clearTimeout(t);
    // deliberately omit gt — typing Expected updates CER in the DOM only
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, source, file, samples.length, appendGeo, gt]);

  const cers = displayResults?.flatMap((x) => x.engines.map((e) => e.cer)).filter((c): c is number => c !== null) ?? [];
  const best = cers.length ? Math.min(...cers) : null;
  const slider = (name: string, v: number, set: (n: number) => void, max: number) => (
    <div className="space-y-2">
      <div className="flex items-center justify-between"><Label className="font-normal text-muted-foreground">{name}</Label><span className="font-mono text-xs tabular-nums">{v.toFixed(2)}</span></div>
      <Slider min={0} max={max} step={0.01} value={[v]} onValueChange={(x) => set(x[0])} />
    </div>
  );

  return (
    <div className="flex min-h-screen w-full bg-background">
      <aside className="sticky top-0 h-screen w-[300px] min-w-[300px] shrink-0 overflow-y-auto overflow-x-hidden border-r bg-white px-6 py-6 space-y-5">
        <div className="flex items-center gap-2">
          <div className="rounded-lg bg-primary p-1.5 text-primary-foreground"><ScanText className="h-5 w-5" /></div>
          <div><h1 className="font-semibold leading-tight">TBR Playground</h1><p className="text-xs text-muted-foreground">Thai box refinement + Tesseract</p></div>
        </div>
        <Separator />
        <div className="space-y-2"><Label>โหมด / Mode</Label>
          <Select value={mode} onValueChange={(v) => setMode(v as "Single" | "Compare" | "Batch" | "Docs" | "Page")}><SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
            <SelectContent><SelectItem value="Single"><span className="flex items-center gap-2"><Square className="h-4 w-4" />Single</span></SelectItem><SelectItem value="Compare"><span className="flex items-center gap-2"><Columns2 className="h-4 w-4" />Compare</span></SelectItem><SelectItem value="Batch"><span className="flex items-center gap-2"><ListChecks className="h-4 w-4" />Batch</span></SelectItem><SelectItem value="Page"><span className="flex items-center gap-2"><FileImage className="h-4 w-4" />Page (CRAFT)</span></SelectItem><SelectItem value="Docs"><span className="flex items-center gap-2"><BookOpen className="h-4 w-4" />Docs</span></SelectItem></SelectContent></Select></div>
        {mode === "Batch" && (
          <div className="space-y-2"><Label className="flex items-center gap-2"><Filter className="h-4 w-4" />Category</Label>
            <Select value={category} onValueChange={setCategory}><SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>{["all", "document", "document_enth", "real_document"].map((c) => <SelectItem key={c} value={c}>{c}</SelectItem>)}</SelectContent></Select></div>)}
        {mode !== "Batch" && mode !== "Docs" && mode !== "Page" && <><div className="space-y-2"><Label>แหล่งภาพ / Source</Label>
          <Select value={source} onValueChange={(v) => setSource(v as "Dataset" | "Upload")}>
            <SelectTrigger><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="Dataset"><span className="flex items-center gap-2"><Database className="h-4 w-4" />Dataset</span></SelectItem>
              <SelectItem value="Upload"><span className="flex items-center gap-2"><Upload className="h-4 w-4" />Upload</span></SelectItem>
            </SelectContent></Select></div>
        {source === "Dataset" ? (
          <div className="space-y-2"><Label>Line <span className="text-muted-foreground font-normal">({samples.length})</span></Label>
            <Select value={String(idx)} onValueChange={(v) => setIdx(+v)}>
              <SelectTrigger><SelectValue placeholder="เลือก sample" /></SelectTrigger>
              <SelectContent>{samples.map((s) => <SelectItem key={s.index} value={String(s.index)}>{s.id} · {s.category} · {s.text.slice(0, 24)}</SelectItem>)}</SelectContent>
            </Select></div>
        ) : (
          <div className="space-y-2"><Label>Upload image</Label>
            <Input type="file" accept="image/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
            <p className="text-xs text-muted-foreground">กรอบเริ่มต้นหาอัตโนมัติจากหมึก</p></div>
        )}</>}
        {mode !== "Compare" && mode !== "Docs" && mode !== "Page" && (
          <div className="space-y-2"><Label>Method</Label>
            <Select value={method} onValueChange={(v) => setMethod(v as Method)}>
              <SelectTrigger><SelectValue /></SelectTrigger>
              <SelectContent>{METHODS.map((m) => <SelectItem key={m} value={m}><span className="flex items-center gap-2 capitalize"><span className="h-2.5 w-2.5 rounded-full" style={{ background: COLORS[m] }} />{m}</span></SelectItem>)}</SelectContent>
            </Select></div>
        )}
        {mode !== "Docs" && mode !== "Page" && <div className="space-y-2"><Label>Box source</Label>
          <Select value={boxSource} onValueChange={(v) => setBoxSource(v as "tight" | "craft")}><SelectTrigger><SelectValue /></SelectTrigger>
            <SelectContent><SelectItem value="tight">Simulated tight box</SelectItem><SelectItem value="craft">CRAFT (real detector)</SelectItem></SelectContent></Select></div>}
        {mode !== "Batch" && mode !== "Docs" && mode !== "Page" && <button className="inline-flex w-full items-center justify-center rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50" onClick={run} disabled={busy || (source === "Upload" && !file)}>{busy ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <Play className="mr-2 h-4 w-4" />}รัน OCR ซ้ำ</button>}
        <Separator />
        <div className="space-y-4">
          <div className="flex items-center gap-2 text-sm font-medium"><SlidersHorizontal className="h-4 w-4" />พารามิเตอร์ <span className="font-normal text-muted-foreground">· realtime</span></div>
          {slider("symmetric r", r, setR, 0.6)}
          {slider("asymmetric rt (top)", rt, setRt, 0.8)}
          {slider("asymmetric rb (bottom)", rb, setRb, 0.8)}
          {slider("adaptive α", alpha, setAlpha, 1)}
        </div>
        <Separator />
        {mode !== "Batch" && mode !== "Docs" && mode !== "Page" && <div className="space-y-2"><Label className="flex items-center gap-2"><FileText className="h-4 w-4" />Expected text <span className="font-normal text-muted-foreground">(live CER)</span></Label>
          <Textarea rows={3} value={gt} onChange={(e) => setGt(e.target.value)} /></div>}
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          {busy ? <><Loader2 className="h-4 w-4 animate-spin" />OCR…</> : <><CheckCircle2 className="h-4 w-4 text-emerald-600" />live</>}
        </div>
      </aside>
      <main className="min-w-0 flex-1 overflow-x-hidden"><div className="mx-auto max-w-6xl space-y-6 px-8 py-8">
        {err && <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700"><AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /><pre className="whitespace-pre-wrap">{err}</pre></div>}
        {mode === "Docs" && <DocsView />}
        {mode === "Page" && <PageView />}
        {mode === "Batch" && <BatchView boxSource={boxSource} engine="tesseract" method={method} category={category} r={r} rt={rt} rb={rb} alpha={alpha} color={COLORS[method]} />}
        {mode !== "Batch" && mode !== "Docs" && mode !== "Page" && !img && <div className="flex h-64 flex-col items-center justify-center gap-2 rounded-xl border border-dashed text-muted-foreground"><ImageIcon className="h-8 w-8" />เลือก sample หรืออัปโหลดรูป</div>}
        {mode !== "Batch" && mode !== "Docs" && mode !== "Page" && img && resp && (<>
          {mode === "Compare" && <div className="flex justify-end"><button onClick={saveImage} disabled={saving} className="inline-flex items-center gap-2 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50">{saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}Save image</button></div>}
          <div ref={capRef} className="space-y-6 bg-white">
          <Card>
            <CardHeader className="flex-row items-center justify-between">
              <CardTitle className="flex items-center gap-2"><Layers className="h-4 w-4" />Boxes <span className="text-xs font-normal text-muted-foreground">live</span></CardTitle>
              <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
                <span className="flex items-center gap-1.5"><span className="h-0 w-4 border-t-2 border-dashed border-[#ff3b3b]" />base</span>
                {METHODS.map((m) => <span key={m} className="flex items-center gap-1.5 capitalize"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: COLORS[m] }} />{m}</span>)}
              </div>
            </CardHeader>
            <CardContent><Overlay src={resp.image ?? img} w={resp.width} h={resp.height} base={resp.base_box} boxes={liveBoxes} /></CardContent>
          </Card>
          {mode === "Compare" && displayResults && displayResults.length > 0 && (
            <Card>
              <CardHeader><CardTitle className="flex items-center gap-2"><Table2 className="h-4 w-4" />Comparison</CardTitle></CardHeader>
              <CardContent>
                <Table>
                  <TableHeader><TableRow><TableHead>Method</TableHead><TableHead>Engine</TableHead><TableHead>Params</TableHead><TableHead>Box (x,y,w,h)</TableHead><TableHead className="text-right">CER</TableHead><TableHead className="text-right">ms</TableHead><TableHead>OCR text</TableHead></TableRow></TableHeader>
                  <TableBody>
                    {gt && <TableRow className="bg-muted/40"><TableCell className="font-medium">Expected</TableCell><TableCell>-</TableCell><TableCell>-</TableCell><TableCell>-</TableCell><TableCell className="text-right">-</TableCell><TableCell className="text-right">-</TableCell><TableCell className="text-base">{gt}</TableCell></TableRow>}
                    {displayResults.flatMap((x) => x.engines.map((e) => { const b = e.cer !== null && e.cer === best; return (
                      <TableRow key={x.method + e.engine} className={b ? "bg-emerald-50" : ""}>
                        <TableCell className="font-medium capitalize"><span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: COLORS[x.method] }} />{x.method}{b && <Trophy className="h-3.5 w-3.5 text-emerald-600" />}</span></TableCell>
                        <TableCell className="text-xs"><span className="flex items-center gap-1.5"><EngIcon e={e.engine} />{engName(e)}</span></TableCell>
                        <TableCell className="font-mono text-xs">{Object.entries(x.params).map(([k, v]) => `${k}=${v}`).join(", ") || "-"}</TableCell>
                        <TableCell className="font-mono text-xs">{x.box.join(",")}</TableCell>
                        <TableCell className={"text-right font-mono " + (b ? "font-semibold text-emerald-700" : "")}>{e.cer !== null ? e.cer.toFixed(3) : "-"}</TableCell>
                        <TableCell className="text-right font-mono text-xs">{fmtMs(e.ms)}</TableCell>
                        <TableCell className="text-base">{e.error ? <span className="text-sm text-red-600">{e.error.slice(0, 80)}</span> : e.hyp || <span className="italic text-muted-foreground">(empty)</span>}</TableCell>
                      </TableRow>); }))}
                  </TableBody>
                  <TableCaption>{source === "Dataset" ? (samples[idx] ? `${samples[idx].id} · ${samples[idx].category}` : "") : (file?.name ?? "upload")} · r={r.toFixed(2)} rt={rt.toFixed(2)} rb={rb.toFixed(2)} α={alpha.toFixed(2)}{best !== null ? " · best row highlighted (lowest CER) · ms = wall-clock latency per OCR call" : " · no Expected → CER n/a"}</TableCaption>
                </Table>
              </CardContent>
            </Card>
          )}
          {mode === "Compare" && displayResults && displayResults.length > 0 && <WinnerSummary results={displayResults} />}
          </div>
          {displayResults && displayResults.length > 0 && (mode === "Single"
            ? <div className="max-w-2xl"><ResultCard r={displayResults[0]!} best={false} /></div>
            : <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">{displayResults.map((x) => <ResultCard key={x.method} r={x} best={best !== null && x.engines.some((e) => e.cer === best)} />)}</div>)}
        </>)}
      </div></main>
    </div>
  );
}
