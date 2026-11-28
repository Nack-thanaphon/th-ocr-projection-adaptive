"use client";
import { fmtMs } from "@/lib/fmt-ms";
import { useRef, useState } from "react";
import { Play, Loader2, Download, Table2, Gauge, Hash, AlertCircle, ListChecks } from "lucide-react";
import { toPng } from "html-to-image";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

const API = process.env.NEXT_PUBLIC_API_URL ?? "";
interface Row { line_id: string; category: string; cer: number; ms: number; hyp: string; ref: string }
interface BatchResp { method: string; engine: string; mean_ms: number | null; params: Record<string, number>; category: string; n: number; mean_cer: number | null;
  by_category: Record<string, { n: number; mean_cer: number }>; rows: Row[] }

interface HeldRes { method: string; best_params: Record<string, number>; tune_cer: number; test_cer: number | null }
interface Held { seed: number; tune_frac: number; n_tune: number; n_test: number; box_source: string; filter: string; engine: string; saved: string; results: HeldRes[] }

export function BatchView({ boxSource, engine, method, category, r, rt, rb, alpha, color }:
  { boxSource: string; engine: string; method: string; category: string; r: number; rt: number; rb: number; alpha: number; color: string }) {
  const [resp, setResp] = useState<BatchResp | null>(null);
  const [busy, setBusy] = useState(false), [saving, setSaving] = useState(false);
  const [err, setErr] = useState("");
  const [filter, setFilter] = useState("all"), [split, setSplit] = useState("all");
  const [held, setHeld] = useState<Held | null>(null), [hbusy, setHbusy] = useState(false);
  const runHeld = async () => {
    setHbusy(true); setErr("");
    try {
      const x = await fetch(`${API}/api/heldout`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine, category, box_source: boxSource, filter }) });
      if (!x.ok) throw new Error(await x.text());
      setHeld(await x.json());
    } catch (e) { setErr(String(e)); } finally { setHbusy(false); }
  };
  const ref = useRef<HTMLDivElement>(null);
  const t0 = useRef(0); const [secs, setSecs] = useState(0);

  const run = async () => {
    setBusy(true); setErr(""); t0.current = Date.now();
    try {
      const x = await fetch(`${API}/api/batch`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine, method, category, r, rt, rb, alpha, box_source: boxSource, filter, split }) });
      if (!x.ok) throw new Error(await x.text());
      setResp(await x.json()); setSecs((Date.now() - t0.current) / 1000);
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  };
  const save = async () => {
    if (!ref.current || !resp) return; setSaving(true);
    try {
      const url = await toPng(ref.current, { pixelRatio: 2, backgroundColor: "#ffffff" });
      const a = document.createElement("a");
      a.download = `tbr-batch_${resp.method}_${resp.category}_a${alpha.toFixed(2)}.png`; a.href = url; a.click();
    } catch (e) { setErr(String(e)); } finally { setSaving(false); }
  };
  const btn = "inline-flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium disabled:opacity-50";
  const p = resp ? Object.entries(resp.params).map(([k, v]) => `${k}=${v}`).join(", ") || "-" : "";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <label className="flex items-center gap-2">Lines <Select value={filter} onValueChange={setFilter}><SelectTrigger className="h-9 w-52"><SelectValue /></SelectTrigger><SelectContent><SelectItem value="all">all</SelectItem><SelectItem value="errors_only">errors_only (original CER &gt; 0)</SelectItem></SelectContent></Select></label>
        <label className="flex items-center gap-2">Split <Select value={split} onValueChange={setSplit}><SelectTrigger className="h-9 w-52"><SelectValue /></SelectTrigger><SelectContent><SelectItem value="all">all</SelectItem><SelectItem value="tune">tune (50%)</SelectItem><SelectItem value="test">test / held-out (50%)</SelectItem></SelectContent></Select></label>
        <span className="text-muted-foreground">box <b>{boxSource}</b></span>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <button onClick={runHeld} disabled={hbusy} className={btn + " border bg-white hover:bg-muted"}>
          {hbusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <ListChecks className="h-4 w-4" />}{hbusy ? "Tuning on tune set… (~1 min)" : "Held-out eval (tune → test)"}</button>
        <button onClick={run} disabled={busy} className={btn + " bg-primary text-primary-foreground hover:opacity-90"}>
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}{busy ? "Running batch…" : "Run batch"}</button>
        {resp && <button onClick={save} disabled={saving} className={btn + " border bg-white hover:bg-muted"}>
          {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}Save image</button>}
        <span className="text-sm text-muted-foreground">engine <b>{engine}</b> · method <b className="capitalize">{method}</b> · category <b>{category}</b></span>
      </div>
      {err && <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700"><AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /><pre className="whitespace-pre-wrap">{err}</pre></div>}
      {!resp && !busy && <div className="flex h-64 flex-col items-center justify-center gap-2 rounded-xl border border-dashed text-muted-foreground"><ListChecks className="h-8 w-8" />เลือก method / category แล้วกด Run batch</div>}
      {held && (
        <Card><CardHeader><CardTitle className="flex items-center gap-2"><Table2 className="h-4 w-4" />Held-out evaluation · tune on {held.n_tune} lines → test on {held.n_test} lines</CardTitle></CardHeader>
          <CardContent><Table>
            <TableHeader><TableRow><TableHead>Method</TableHead><TableHead>Best params (tune)</TableHead><TableHead className="text-right">Tune CER</TableHead><TableHead className="text-right">Held-out CER</TableHead></TableRow></TableHeader>
            <TableBody>{held.results.map((h) => {
              const best = Math.min(...held.results.map((q) => q.test_cer ?? 9));
              return <TableRow key={h.method} className={h.test_cer === best ? "bg-emerald-50" : ""}><TableCell className="capitalize">{h.method}</TableCell>
                <TableCell className="font-mono text-xs">{Object.entries(h.best_params).map(([k, v]) => `${k}=${v}`).join(", ") || "-"}</TableCell>
                <TableCell className="text-right font-mono">{h.tune_cer.toFixed(4)}</TableCell><TableCell className="text-right font-mono font-semibold">{h.test_cer?.toFixed(4) ?? "-"}</TableCell></TableRow>; })}
            </TableBody>
            <TableCaption>seed={held.seed} · split by line_id hash · box={held.box_source} · lines={held.filter} · {held.engine} · saved {held.saved}</TableCaption>
          </Table></CardContent></Card>)}
      {resp && (
        <div ref={ref} className="space-y-6 bg-white p-1">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <Card><CardHeader><CardTitle className="flex items-center gap-2 text-sm text-muted-foreground"><Gauge className="h-4 w-4" />Mean CER</CardTitle></CardHeader>
              <CardContent><div className="font-mono text-3xl font-semibold">{resp.mean_cer?.toFixed(4) ?? "-"}</div>
                <p className="text-xs text-muted-foreground">accuracy ≈ {resp.mean_cer !== null ? ((1 - resp.mean_cer) * 100).toFixed(1) : "-"}% (1−CER)</p></CardContent></Card>
            <Card><CardHeader><CardTitle className="flex items-center gap-2 text-sm text-muted-foreground"><Hash className="h-4 w-4" />Lines (n)</CardTitle></CardHeader>
              <CardContent><div className="font-mono text-3xl font-semibold">{resp.n}</div><p className="text-xs text-muted-foreground">{secs.toFixed(1)} s total · mean {fmtMs(resp.mean_ms)}/line ({resp.engine})</p></CardContent></Card>
            <Card><CardHeader><CardTitle className="flex items-center gap-2 text-sm text-muted-foreground"><span className="h-3 w-3 rounded-full" style={{ background: color }} />Method</CardTitle></CardHeader>
              <CardContent><div className="text-2xl font-semibold capitalize">{resp.method}</div><p className="font-mono text-xs text-muted-foreground">{p}</p></CardContent></Card>
          </div>
          <Card><CardHeader><CardTitle className="flex items-center gap-2"><Table2 className="h-4 w-4" />Mean CER by category</CardTitle></CardHeader>
            <CardContent><Table>
              <TableHeader><TableRow><TableHead>Category</TableHead><TableHead className="text-right">n</TableHead><TableHead className="text-right">Mean CER</TableHead></TableRow></TableHeader>
              <TableBody>
                {Object.entries(resp.by_category).map(([k, v]) => <TableRow key={k}><TableCell>{k}</TableCell><TableCell className="text-right font-mono">{v.n}</TableCell><TableCell className="text-right font-mono">{v.mean_cer.toFixed(4)}</TableCell></TableRow>)}
                <TableRow className="bg-muted/40 font-semibold"><TableCell>All</TableCell><TableCell className="text-right font-mono">{resp.n}</TableCell><TableCell className="text-right font-mono">{resp.mean_cer?.toFixed(4) ?? "-"}</TableCell></TableRow>
              </TableBody></Table></CardContent></Card>
          <Card><CardHeader><CardTitle className="flex items-center gap-2"><Table2 className="h-4 w-4" />Per-line results</CardTitle></CardHeader>
            <CardContent><Table>
              <TableHeader><TableRow><TableHead>Line</TableHead><TableHead>Category</TableHead><TableHead className="text-right">CER</TableHead><TableHead className="text-right">ms</TableHead><TableHead>Expected</TableHead><TableHead>OCR</TableHead></TableRow></TableHeader>
              <TableBody>{resp.rows.map((x) => (
                <TableRow key={x.line_id}><TableCell className="font-mono text-xs">{x.line_id}</TableCell><TableCell className="text-xs">{x.category}</TableCell>
                  <TableCell className={"text-right font-mono " + (x.cer === 0 ? "text-emerald-700" : x.cer > 0.5 ? "text-red-600" : "")}>{x.cer.toFixed(3)}</TableCell><TableCell className="text-right font-mono text-xs">{fmtMs(x.ms)}</TableCell>
                  <TableCell>{x.ref}</TableCell><TableCell>{x.hyp || <span className="italic text-muted-foreground">(empty)</span>}</TableCell></TableRow>))}
              </TableBody>
              <TableCaption>thai-ocr-evaluation · box {boxSource} · lines {filter} · split {split} · {resp.category} · {resp.engine} · {resp.method} ({p}) · n={resp.n} · mean CER {resp.mean_cer?.toFixed(4)}</TableCaption>
            </Table></CardContent></Card>
        </div>)}
    </div>
  );
}
