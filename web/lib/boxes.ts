/** Client-side box padding for instant overlay (mirrors tbr/methods/fixed.py). Adaptive needs the API. */

export type Box = [number, number, number, number];

export function clampBox(box: Box, imgH: number): Box {
  const [x, y, w, h] = box;
  const y0 = Math.max(0, y);
  const y1 = Math.min(imgH, y + h);
  return [x, y0, w, y1 - y0];
}

export function asymmetricBox(box: Box, imgH: number, rt: number, rb: number): Box {
  const [x, y, w, h] = box;
  const pt = Math.round(rt * h);
  const pb = Math.round(rb * h);
  return clampBox([x, y - pt, w, h + pt + pb], imgH);
}

export function symmetricBox(box: Box, imgH: number, r: number): Box {
  return asymmetricBox(box, imgH, r, r);
}

export function originalBox(box: Box, imgH: number): Box {
  return clampBox(box, imgH);
}
