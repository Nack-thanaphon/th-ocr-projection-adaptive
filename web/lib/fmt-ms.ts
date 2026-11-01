import { formatDuration, intervalToDuration } from "date-fns";

/** Readable latency: <1 s → "73.4 ms", <60 s → "1.25 s", else date-fns duration ("1 minute 5 seconds"). */
export function fmtMs(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "-";
  const a = Math.abs(v), sign = v < 0 ? "-" : "";
  if (a < 1000) return `${sign}${a.toFixed(1)} ms`;
  if (a < 60000) return `${sign}${(a / 1000).toFixed(2)} s`;
  const d = intervalToDuration({ start: 0, end: Math.round(a) });
  return sign + formatDuration(d, { format: ["hours", "minutes", "seconds"] });
}
