/** Character error rate with NFC normalisation (mirrors tbr/eval/cer.py). */

function normalize(s: string): string {
  return [...s.normalize("NFC")].filter((c) => !/\s/u.test(c)).join("");
}

function levenshtein(a: string, b: string): number {
  const prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur.push(Math.min(prev[j]! + 1, cur[j - 1]! + 1, prev[j - 1]! + (a[i - 1] !== b[j - 1] ? 1 : 0)));
    }
    for (let j = 0; j <= b.length; j++) prev[j] = cur[j]!;
  }
  return prev[b.length]!;
}

export function cer(hyp: string, ref: string): number {
  const h = normalize(hyp);
  const r = normalize(ref);
  return levenshtein(h, r) / Math.max(1, r.length);
}
