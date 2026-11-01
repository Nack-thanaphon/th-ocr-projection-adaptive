"use client";
import { Trophy, Timer, Target, ArrowRightLeft, Cpu, Cloud } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { fmtMs } from "@/lib/fmt-ms";

type Engine = "tesseract" | "typhoon";
interface EngRes { engine: Engine; model: string | null; ms: number; cer: number | null; error?: string }
interface Result { method: string; engines: EngRes[] }
interface Combo { method: string; engine: Engine; label: string; cer: number | null; ms: number }

const engLabel = (e: EngRes) => (e.engine === "tesseract" ? "Tesseract" : `VLM ${e.model ?? ""}`.trim());
const sgn = (n: number, d = 3) => (n > 0 ? "+" : n < 0 ? "−" : "±") + Math.abs(n).toFixed(d);
const sgnMs = (n: number) => (n > 0 ? "+" : n < 0 ? "−" : "±") + fmtMs(Math.abs(n));
const Icon = ({ e }: { e: Engine }) => (e === "tesseract" ? <Cpu className="h-3.5 w-3.5" /> : <Cloud className="h-3.5 w-3.5" />);

function Verdict({ a, b }: { a: Combo; b: Combo }) {
  const parts: string[] = [];
  if (a.cer !== null && b.cer !== null) {
    const d = b.cer - a.cer;
    parts.push(d === 0 ? "CER เท่ากัน" : `${d > 0 ? a.label : b.label} แม่นกว่า (CER ต่างกัน ${Math.abs(d).toFixed(3)}, ${(Math.abs(d) * 100).toFixed(1)} จุด%)`);
  }
  const t = b.ms - a.ms;
  parts.push(`${t > 0 ? a.label : b.label} เร็วกว่า ${fmtMs(Math.abs(t))}${Math.min(a.ms, b.ms) > 0 ? ` (${(Math.max(a.ms, b.ms) / Math.min(a.ms, b.ms)).toFixed(1)}×)` : ""}`);
  return <span>{parts.join(" · ")}</span>;
}

export function WinnerSummary({ results }: { results: Result[] }) {
  const combos: Combo[] = results.flatMap((r) => r.engines.filter((e) => !e.error).map((e) => ({ method: r.method, engine: e.engine, label: `${r.method} + ${engLabel(e)}`, cer: e.cer, ms: e.ms })));
  if (combos.length < 2) return null;
  const withCer = combos.filter((c) => c.cer !== null);
  const bestCer = withCer.length ? withCer.reduce((a, b) => (b.cer! < a.cer! || (b.cer === a.cer && b.ms < a.ms) ? b : a)) : null;
  const fastest = combos.reduce((a, b) => (b.ms < a.ms ? b : a));
  const engines = Array.from(new Set(combos.map((c) => c.engine)));
  const bestPerEngine = engines.map((en) => { const cs = combos.filter((c) => c.engine === en); const cc = cs.filter((c) => c.cer !== null); return cc.length ? cc.reduce((a, b) => (b.cer! < a.cer! || (b.cer === a.cer && b.ms < a.ms) ? b : a)) : cs.reduce((a, b) => (b.ms < a.ms ? b : a)); });
  const pairs: [Combo, Combo][] = [];
  if (engines.length === 2) {
    const methods = Array.from(new Set(combos.map((c) => c.method)));
    for (const m of methods) { const a = combos.find((c) => c.method === m && c.engine === "tesseract"); const b = combos.find((c) => c.method === m && c.engine !== "tesseract"); if (a && b) pairs.push([a, b]); }
  }
  const origOf = (en: Engine) => combos.find((c) => c.engine === en && c.method === "original");
  return (
    <Card>
      <CardHeader><CardTitle className="flex items-center gap-2"><Trophy className="h-4 w-4" />สรุปผู้ชนะ (model + method)</CardTitle></CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3">
            <div className="flex items-center gap-1.5 text-xs text-emerald-700"><Target className="h-3.5 w-3.5" />แม่นที่สุด (CER ต่ำสุด)</div>
            {bestCer ? <><div className="mt-1 flex items-center gap-1.5 font-semibold capitalize"><Icon e={bestCer.engine} />{bestCer.label}</div>
              <div className="font-mono text-sm">CER {bestCer.cer!.toFixed(3)} · {fmtMs(bestCer.ms)}</div></> : <div className="mt-1 text-sm text-muted-foreground">ไม่มี Expected → วัด CER ไม่ได้</div>}
          </div>
          <div className="rounded-lg border border-sky-200 bg-sky-50 p-3">
            <div className="flex items-center gap-1.5 text-xs text-sky-700"><Timer className="h-3.5 w-3.5" />เร็วที่สุด</div>
            <div className="mt-1 flex items-center gap-1.5 font-semibold capitalize"><Icon e={fastest.engine} />{fastest.label}</div>
            <div className="font-mono text-sm">{fmtMs(fastest.ms)}{fastest.cer !== null ? ` · CER ${fastest.cer.toFixed(3)}` : ""}</div>
          </div>
        </div>
        {bestPerEngine.length > 0 && <div>
          <div className="mb-1 text-xs font-medium text-muted-foreground">วิธีที่ดีที่สุดของแต่ละ engine (เทียบกับ original ของ engine เดียวกัน)</div>
          <Table><TableHeader><TableRow><TableHead>Engine</TableHead><TableHead>Best method</TableHead><TableHead className="text-right">CER</TableHead><TableHead className="text-right">ΔCER vs original</TableHead><TableHead className="text-right">เวลา</TableHead></TableRow></TableHeader>
            <TableBody>{bestPerEngine.map((c) => { const o = origOf(c.engine); const d = o && o.cer !== null && c.cer !== null ? c.cer - o.cer : null; return (
              <TableRow key={c.engine}><TableCell><span className="flex items-center gap-1.5"><Icon e={c.engine} />{c.label.split(" + ")[1]}</span></TableCell><TableCell className="capitalize">{c.method}</TableCell>
                <TableCell className="text-right font-mono">{c.cer !== null ? c.cer.toFixed(3) : "-"}</TableCell>
                <TableCell className={"text-right font-mono " + (d !== null && d < 0 ? "text-emerald-700" : "")}>{d !== null ? sgn(d) : "-"}</TableCell>
                <TableCell className="text-right font-mono">{fmtMs(c.ms)}</TableCell></TableRow>); })}</TableBody></Table>
        </div>}
        {pairs.length > 0 && <div>
          <div className="mb-1 flex items-center gap-1.5 text-xs font-medium text-muted-foreground"><ArrowRightLeft className="h-3.5 w-3.5" />เทียบ engine ต่อ method (Δ = VLM − Tesseract; ΔCER ติดลบ = VLM แม่นกว่า, Δเวลา บวก = VLM ช้ากว่า)</div>
          <Table><TableHeader><TableRow><TableHead>Method</TableHead><TableHead className="text-right">CER Tess.</TableHead><TableHead className="text-right">CER VLM</TableHead><TableHead className="text-right">ΔCER</TableHead><TableHead className="text-right">เวลา Tess.</TableHead><TableHead className="text-right">เวลา VLM</TableHead><TableHead className="text-right">Δเวลา</TableHead><TableHead>สรุป</TableHead></TableRow></TableHeader>
            <TableBody>{pairs.map(([a, b]) => { const dc = a.cer !== null && b.cer !== null ? b.cer - a.cer : null; return (
              <TableRow key={a.method}><TableCell className="capitalize font-medium">{a.method}</TableCell>
                <TableCell className="text-right font-mono">{a.cer !== null ? a.cer.toFixed(3) : "-"}</TableCell>
                <TableCell className="text-right font-mono">{b.cer !== null ? b.cer.toFixed(3) : "-"}</TableCell>
                <TableCell className={"text-right font-mono " + (dc === null ? "" : dc < 0 ? "text-emerald-700" : dc > 0 ? "text-red-600" : "")}>{dc !== null ? sgn(dc) : "-"}</TableCell>
                <TableCell className="text-right font-mono">{fmtMs(a.ms)}</TableCell><TableCell className="text-right font-mono">{fmtMs(b.ms)}</TableCell>
                <TableCell className="text-right font-mono">{sgnMs(b.ms - a.ms)}</TableCell>
                <TableCell className="text-xs"><Verdict a={{ ...a, label: "Tesseract" }} b={{ ...b, label: "VLM" }} /></TableCell></TableRow>); })}</TableBody></Table>
        </div>}
        {bestCer && fastest !== bestCer && <p className="text-sm"><span className="font-medium">แม่นสุด vs เร็วสุด:</span> <Verdict a={bestCer} b={fastest} /></p>}
      </CardContent>
    </Card>
  );
}
